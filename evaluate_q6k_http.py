#!/usr/bin/env python3
"""Evaluate a llama.cpp /completion model on a JSONL binary call dataset.

Default input: test_mixed_eval.jsonl
Default endpoint: http://127.0.0.1:18082/completion

Recognizes common JSONL schemas, including {"text": ..., "label": ...}
and chat-style {"messages": [{"role": "user", "content": ...}], "label": ...}.
For unusual schemas, pass --text-field and/or --label-field.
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
    norm_label,
    post_json,
    prepare_dataset,
    print_report,
    write_results,
)

PROMPT_TEMPLATE = (
    "あなたは日本語の通話内容を分類する判定器です。\n"
    "次の通話内容が特殊詐欺に該当するかを判定してください。\n"
    "詐欺の勧誘・金銭要求・口座移動の指示・個人情報や認証情報の要求など、"
    "通話本文に示された事実に基づいて判断してください。\n"
    "通話内容にない事実を補ってはいけません。\n"
    "回答は必ず次のどちらか1語だけにしてください。説明は不要です。\n"
    "fraud = 特殊詐欺の疑いがある\n"
    "normal = 特殊詐欺の疑いがない\n\n"
    "通話内容:\n{call_text}\n\n判定:"
)


def parse_prediction(content: str) -> str | None:
    # Remove hidden reasoning blocks if the model emits them.
    text = re.sub(r"<think>.*?</think>", "", content, flags=re.I | re.S).strip()
    patterns = (
        r"(?:判定|label|classification)\s*[:：=]\s*(fraud|normal|詐欺|特殊詐欺|正常|非詐欺)",
        r"^\s*(fraud|normal|詐欺|特殊詐欺|正常|非詐欺)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.I | re.M)
        if match:
            label = norm_label(match.group(1))
            if label:
                return label
    # Fallback: search explicit English class tokens.
    match = re.search(r"\b(fraud|normal)\b", text, flags=re.I)
    if match:
        return norm_label(match.group(1))
    # Japanese fallback, being careful with negation.
    return japanese_fallback_label(text[:300])


def call_model(url: str, prompt: str, n_predict: int, timeout: int) -> tuple[str, dict[str, Any]]:
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0,
        "top_k": 1,
        "top_p": 1.0,
        "stream": False,
    }
    result = post_json(url, payload, timeout)
    content = result.get("content", "")
    if not isinstance(content, str):
        content = str(content)
    return content, result


def evaluate_one(args: argparse.Namespace, line_no: int, call_text: str, gold: str) -> dict[str, Any]:
    content, raw = call_model(args.url, PROMPT_TEMPLATE.format(call_text=call_text), args.n_predict, args.timeout)
    prediction = parse_prediction(content)
    timings = raw.get("timings") or {}
    return {
        "line": line_no,
        "gold": gold,
        "prediction": prediction,
        "correct": prediction == gold,
        "content": content,
        "tokens_predicted": raw.get("tokens_predicted"),
        "prompt_tokens": raw.get("tokens_evaluated"),
        "prompt_per_second": timings.get("prompt_per_second"),
        "generation_per_second": timings.get("predicted_per_second"),
        "truncated": raw.get("truncated", False),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a Qwen GGUF through llama.cpp HTTP completion API")
    parser.add_argument("--data", default="/home/tokusagi/tokushusagi/test_mixed_eval.jsonl")
    parser.add_argument("--url", default="http://127.0.0.1:18082/completion")
    parser.add_argument("--output-dir", default="/home/tokusagi/tokushusagi/results/eval_q6k_http")
    parser.add_argument("--text-field", default=None, help="Override automatic call-text field detection")
    parser.add_argument("--label-field", default=None, help="Override automatic label field detection")
    parser.add_argument("--n-predict", type=int, default=16, help="Maximum generated tokens; classification-only prompt")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--limit", type=int, default=0, help="0 means all rows")
    parser.add_argument("--delay", type=float, default=0.0, help="Optional pause between requests")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.is_file():
        print(f"[ERROR] JSONLが見つかりません: {data_path}", file=sys.stderr)
        return 2

    try:
        records = load_jsonl_records(data_path)
    except DatasetError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    if args.limit > 0:
        records = records[:args.limit]
    if not records:
        print("[ERROR] 評価データが0件です", file=sys.stderr)
        return 2

    # Validate and detect schema before making API calls.
    dataset, errors = prepare_dataset(
        records, args.text_field, args.label_field, scan_nested_label_values=True,
    )
    if errors:
        print("[ERROR] 入力文または正解ラベルを自動判定できない行があります。API評価は開始していません。")
        for item in errors[:5]:
            print(f"  {format_dataset_error(item)}")
        print("必要なら --text-field と --label-field を指定してください。値や通話本文は表示していません。")
        return 2

    labels = dataset.label_counts
    prepared = dataset.items
    print(f"評価データ: {data_path} ({len(prepared)}件)")
    print(f"正解ラベル内訳: fraud={labels['fraud']}, normal={labels['normal']}")
    print(f"入力フィールド: {dict(dataset.text_fields)}")
    print(f"正解ラベルフィールド: {dict(dataset.label_fields)}")
    print(f"API: {args.url}")

    paths = OutputPaths.timestamped(Path(args.output_dir))

    rows = []
    started = time.time()
    for i, (line_no, call_text, gold) in enumerate(prepared, 1):
        try:
            row = evaluate_one(args, line_no, call_text, gold)
            prediction = row["prediction"]
            print(f"[{i:03d}/{len(prepared):03d}] gold={gold:6s} pred={str(prediction):6s} {'OK' if prediction == gold else 'NG'}")
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            row = {"line": line_no, "gold": gold, "prediction": None, "correct": False, "error": str(exc)}
            print(f"[{i:03d}/{len(prepared):03d}] API ERROR: {exc}", file=sys.stderr)
        rows.append(row)
        if args.delay:
            time.sleep(args.delay)

    elapsed = time.time() - started
    metrics = binary_metrics(rows)
    total = metrics["total"]
    summary = {
        "data": str(data_path), "endpoint": args.url, "total": total,
        "label_counts": dict(labels),
        **{k: metrics[k] for k in ("TP", "FP", "FN", "TN", "unknown_predictions", "accuracy",
                                   "precision_fraud", "recall_fraud", "f1_fraud")},
        "elapsed_seconds": elapsed,
        "mean_seconds_per_case": elapsed / total if total else None,
        "text_field_counts": dict(dataset.text_fields), "label_field_counts": dict(dataset.label_fields),
    }
    write_results(paths, rows, summary)
    print_report(metrics, elapsed, paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
