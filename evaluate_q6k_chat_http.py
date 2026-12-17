#!/usr/bin/env python3
"""Evaluate a llama.cpp Qwen model through Chat Completions with thinking disabled.

Default dataset: /home/tokusagi/tokushusagi/test_mixed_eval.jsonl
Default endpoint: http://127.0.0.1:18082/v1/chat/completions

The script keeps call transcripts out of logs and result files by default.
It stores model responses, labels, token usage, finish reasons, and metrics.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError

from fraud_eval_common import (
    DatasetError,
    OutputPaths,
    binary_metrics,
    format_dataset_error,
    japanese_fallback_label,
    load_jsonl_records,
    post_json,
    prepare_dataset,
    print_report,
    write_results,
)

SYSTEM_TEXT = (
    "あなたは日本語の通話内容を二値分類する判定器です。"
    "通話本文に実際に書かれている情報だけを根拠に判定してください。"
    "特殊詐欺の疑いがある場合は fraud、疑いがない場合は normal と判断します。"
    "通話本文に存在しない事実を補ってはいけません。"
    "回答は fraud または normal の1語だけにしてください。"
    "説明、理由、思考過程、タグ、Markdownは出力しないでください。"
)


def parse_prediction(content: str) -> str | None:
    text = content.strip()
    # The intended response is one label; accept a label surrounded by whitespace/punctuation.
    match = re.search(r"(?i)(?<![a-z])(fraud|normal)(?![a-z])", text)
    if match:
        return match.group(1).lower()
    # Japanese fallback for models that disregard the one-word output instruction.
    return japanese_fallback_label(text[:500])


def call_chat_api(
    url: str,
    model: str,
    system_text: str,
    call_text: str,
    max_tokens: int,
    timeout: int,
) -> tuple[str, dict[str, Any]]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_text},
            {"role": "user", "content": "通話内容:\n" + call_text},
        ],
        "temperature": 0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    result = post_json(url, payload, timeout)
    choices = result.get("choices") or []
    if not choices:
        raise ValueError(f"API response has no choices: {json.dumps(result, ensure_ascii=False)[:1000]}")
    choice = choices[0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    if not isinstance(content, str):
        content = str(content)
    # Return response data for audit without including the input transcript.
    metadata = {
        "finish_reason": choice.get("finish_reason"),
        "usage": result.get("usage", {}),
        "model": result.get("model"),
        "reasoning_content_present": bool(message.get("reasoning_content")),
    }
    return content, metadata


def evaluate_one(args: argparse.Namespace, line_no: int, call_text: str, gold: str) -> dict[str, Any]:
    content, metadata = call_chat_api(
        args.url, args.model, SYSTEM_TEXT, call_text, args.max_tokens, args.timeout,
    )
    prediction = parse_prediction(content)
    usage = metadata.get("usage") or {}
    return {
        "line": line_no,
        "gold": gold,
        "prediction": prediction,
        "correct": prediction == gold,
        "content": content,
        "finish_reason": metadata.get("finish_reason"),
        "completion_tokens": usage.get("completion_tokens"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "reasoning_content_present": metadata.get("reasoning_content_present", False),
        "error": None,
    }


def error_row(line_no: int, gold: str, exc: Exception) -> dict[str, Any]:
    return {
        "line": line_no, "gold": gold, "prediction": None,
        "correct": False, "content": "", "finish_reason": None,
        "completion_tokens": None, "prompt_tokens": None,
        "total_tokens": None, "reasoning_content_present": False,
        "error": f"{type(exc).__name__}: {exc}",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a Qwen GGUF through llama.cpp Chat Completions with thinking disabled")
    parser.add_argument("--data", default="/home/tokusagi/tokushusagi/test_mixed_eval.jsonl")
    parser.add_argument("--url", default="http://127.0.0.1:18082/v1/chat/completions")
    parser.add_argument("--model", default="Qwen3.5-4B-ZenSagi")
    parser.add_argument("--output-dir", default="/home/tokusagi/tokushusagi/results/eval_q6k_trained_chat")
    parser.add_argument("--text-field", default="conversation")
    parser.add_argument("--label-field", default="gold_label")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--limit", type=int, default=0, help="0 means all rows")
    parser.add_argument("--delay", type=float, default=0.0)
    parser.add_argument("--save-transcripts", action="store_true", help="Include call transcripts in JSONL/CSV; disabled by default")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.is_file():
        print(f"[ERROR] JSONLが見つかりません: {data_path}", file=sys.stderr)
        return 2
    if args.max_tokens < 1:
        print("[ERROR] --max-tokens は1以上にしてください", file=sys.stderr)
        return 2

    try:
        records = load_jsonl_records(data_path)
    except (OSError, DatasetError) as exc:
        print(f"[ERROR] データ読み込み失敗: {exc}", file=sys.stderr)
        return 2

    if args.limit > 0:
        records = records[:args.limit]
    if not records:
        print("[ERROR] 評価データが0件です", file=sys.stderr)
        return 2

    dataset, errors = prepare_dataset(records, args.text_field, args.label_field)
    if errors:
        print("[ERROR] 入力文または正解ラベルを読み取れない行があります。API評価は開始していません。")
        for item in errors[:5]:
            print(format_dataset_error(item))
        return 2

    label_counts = dataset.label_counts
    prepared = dataset.items
    print(f"評価データ: {data_path} ({len(prepared)}件)")
    print(f"正解ラベル内訳: fraud={label_counts['fraud']}, normal={label_counts['normal']}")
    print(f"入力フィールド: {dict(dataset.text_fields)}")
    print(f"正解ラベルフィールド: {dict(dataset.label_fields)}")
    print(f"API: {args.url}")
    print("Thinking: disabled (chat_template_kwargs.enable_thinking=false)")
    print(f"max_tokens: {args.max_tokens}")

    paths = OutputPaths.timestamped(Path(args.output_dir))

    rows: list[dict[str, Any]] = []
    started = time.time()
    for index, (line_no, call_text, gold) in enumerate(prepared, 1):
        try:
            row = evaluate_one(args, line_no, call_text, gold)
            prediction = row["prediction"]
            status = "OK" if prediction == gold else ("UNKNOWN" if prediction is None else "NG")
            print(f"[{index:03d}/{len(prepared):03d}] gold={gold:6s} pred={str(prediction):6s} {status} tokens={row['completion_tokens']} finish={row['finish_reason']}")
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, OSError, ValueError) as exc:
            row = error_row(line_no, gold, exc)
            print(f"[{index:03d}/{len(prepared):03d}] API ERROR: {row['error']}", file=sys.stderr)
        if args.save_transcripts:
            row["conversation"] = call_text
        rows.append(row)
        if args.delay:
            time.sleep(args.delay)

    elapsed = time.time() - started
    metrics = binary_metrics(rows)
    total = metrics["total"]
    summary = {
        "data": str(data_path), "endpoint": args.url, "model_alias": args.model,
        "thinking_enabled": False, "max_tokens": args.max_tokens,
        "total": total, "label_counts": dict(label_counts),
        **{k: metrics[k] for k in ("TP", "FP", "FN", "TN", "unknown_predictions", "correct", "accuracy",
                                   "precision_fraud", "recall_fraud", "f1_fraud")},
        "elapsed_seconds": elapsed,
        "mean_seconds_per_case": elapsed / total if total else None,
        "text_field_counts": dict(dataset.text_fields),
        "label_field_counts": dict(dataset.label_fields),
    }
    write_results(paths, rows, summary)
    print_report(metrics, elapsed, paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
