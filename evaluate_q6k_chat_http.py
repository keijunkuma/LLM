#!/usr/bin/env python3
"""Evaluate a llama.cpp Qwen model through Chat Completions with thinking disabled.

Default dataset: /home/tokusagi/tokushusagi/test_mixed_eval.jsonl
Default endpoint: http://127.0.0.1:18082/v1/chat/completions

The script keeps call transcripts out of logs and result files by default.
It stores model responses, labels, token usage, finish reasons, and metrics.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

LABEL_KEYS = (
    "label", "gold_label", "ground_truth", "true_label", "target_label",
    "category", "class", "answer_label", "expected_label", "正解ラベル", "ラベル",
)
TEXT_KEYS = (
    "text", "call_text", "transcript", "transcription", "utterance",
    "input_text", "call", "dialogue", "content", "prompt", "input",
    "conversation", "電話内容", "通話内容", "本文", "文字起こし", "会話内容",
)


def norm_label(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "fraud" if value else "normal"
    if isinstance(value, (int, float)):
        if value == 1:
            return "fraud"
        if value == 0:
            return "normal"
    s = str(value).strip().lower()
    s = re.sub(r"[\s_]+", "-", s)
    normal_exact = {
        "normal", "non-fraud", "nonfraud", "legitimate", "ham", "safe",
        "negative", "正常", "非詐欺", "詐欺ではない", "一般", "一般通話",
    }
    fraud_exact = {"fraud", "scam", "special-fraud", "specialfraud", "詐欺", "特殊詐欺", "positive", "suspicious"}
    if s in normal_exact:
        return "normal"
    if s in fraud_exact:
        return "fraud"
    if any(x in s for x in ("non-fraud", "nonfraud", "非詐欺", "詐欺ではない", "正常")):
        return "normal"
    if any(x in s for x in ("fraud", "scam", "特殊詐欺", "詐欺")):
        return "fraud"
    return None


def as_text(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                part = item.get("text") or item.get("content")
                if isinstance(part, str) and part.strip():
                    parts.append(part.strip())
        return "\n".join(parts) if parts else None
    if isinstance(value, dict):
        for key in ("text", "content", "transcript", "value"):
            if key in value:
                found = as_text(value[key])
                if found:
                    return found
    return None


def extract_text(record: dict[str, Any], field: str | None) -> tuple[str | None, str | None]:
    if field:
        return as_text(record.get(field)), field
    messages = record.get("messages")
    if isinstance(messages, list):
        for msg in reversed(messages):
            if isinstance(msg, dict) and str(msg.get("role", "")).lower() in {"user", "human"}:
                found = as_text(msg.get("content", msg.get("text")))
                if found:
                    return found, "messages[user].content"
    for key in TEXT_KEYS:
        if key in record:
            found = as_text(record[key])
            if found:
                return found, key
    for parent in ("data", "input", "example", "call_record"):
        value = record.get(parent)
        if isinstance(value, dict):
            for key in TEXT_KEYS:
                if key in value:
                    found = as_text(value[key])
                    if found:
                        return found, f"{parent}.{key}"
            found = as_text(value)
            if found:
                return found, parent
        elif isinstance(value, str) and value.strip():
            return value.strip(), parent
    return None, None


def extract_label(record: dict[str, Any], field: str | None) -> tuple[str | None, str | None]:
    if field:
        return norm_label(record.get(field)), field
    for key in LABEL_KEYS:
        if key in record:
            label = norm_label(record[key])
            if label:
                return label, key
    for parent in ("target", "output", "answer", "metadata", "labels"):
        value = record.get(parent)
        if isinstance(value, dict):
            for key in LABEL_KEYS:
                if key in value:
                    label = norm_label(value[key])
                    if label:
                        return label, f"{parent}.{key}"
        else:
            label = norm_label(value)
            if label:
                return label, parent
    return None, None


def parse_prediction(content: str) -> str | None:
    text = content.strip()
    # The intended response is one label; accept a label surrounded by whitespace/punctuation.
    match = re.search(r"(?i)(?<![a-z])(fraud|normal)(?![a-z])", text)
    if match:
        return match.group(1).lower()
    # Japanese fallback for models that disregard the one-word output instruction.
    first = text[:500]
    if re.search(r"詐欺ではない|非詐欺|詐欺の可能性は低|詐欺とは考えにく|正常な通話", first):
        return "normal"
    if re.search(r"特殊詐欺|詐欺の疑い|詐欺の可能性が高|詐欺と判断", first):
        return "fraud"
    return None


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
    request = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))
    choices = result.get("choices") or []
    if not choices:
        raise ValueError(f"API response has no choices: {json.dumps(result, ensure_ascii=False)[:1000]}")
    choice = choices[0]
    message = choice.get("message") or {}
    content = message.get("content", "")
    if content is None:
        content = ""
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

    records: list[tuple[int, dict[str, Any]]] = []
    try:
        with data_path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError(f"{line_no}行目がJSONオブジェクトではありません")
                records.append((line_no, obj))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"[ERROR] データ読み込み失敗: {exc}", file=sys.stderr)
        return 2

    if args.limit > 0:
        records = records[:args.limit]
    if not records:
        print("[ERROR] 評価データが0件です", file=sys.stderr)
        return 2

    prepared: list[tuple[int, str, str]] = []
    text_fields = Counter()
    label_fields = Counter()
    errors = []
    for line_no, record in records:
        text, text_key = extract_text(record, args.text_field)
        label, label_key = extract_label(record, args.label_field)
        if not text or not label:
            errors.append((line_no, list(record.keys()), text_key, label_key, bool(text), label))
        else:
            prepared.append((line_no, text, label))
            text_fields[text_key or "unknown"] += 1
            label_fields[label_key or "unknown"] += 1
    if errors:
        print("[ERROR] 入力文または正解ラベルを読み取れない行があります。API評価は開始していません。")
        for item in errors[:5]:
            print(f"line={item[0]}, keys={item[1]}, text_key={item[2]}, label_key={item[3]}, text_found={item[4]}, label={item[5]}")
        return 2

    label_counts = Counter(label for _, _, label in prepared)
    print(f"評価データ: {data_path} ({len(prepared)}件)")
    print(f"正解ラベル内訳: fraud={label_counts['fraud']}, normal={label_counts['normal']}")
    print(f"入力フィールド: {dict(text_fields)}")
    print(f"正解ラベルフィールド: {dict(label_fields)}")
    print(f"API: {args.url}")
    print("Thinking: disabled (chat_template_kwargs.enable_thinking=false)")
    print(f"max_tokens: {args.max_tokens}")

    system_text = (
        "あなたは日本語の通話内容を二値分類する判定器です。"
        "通話本文に実際に書かれている情報だけを根拠に判定してください。"
        "特殊詐欺の疑いがある場合は fraud、疑いがない場合は normal と判断します。"
        "通話本文に存在しない事実を補ってはいけません。"
        "回答は fraud または normal の1語だけにしてください。"
        "説明、理由、思考過程、タグ、Markdownは出力しないでください。"
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    jsonl_path = out_dir / f"predictions_{stamp}.jsonl"
    csv_path = out_dir / f"predictions_{stamp}.csv"
    summary_path = out_dir / f"summary_{stamp}.json"

    rows: list[dict[str, Any]] = []
    started = time.time()
    for index, (line_no, call_text, gold) in enumerate(prepared, 1):
        try:
            content, metadata = call_chat_api(
                args.url, args.model, system_text, call_text,
                args.max_tokens, args.timeout,
            )
            prediction = parse_prediction(content)
            usage = metadata.get("usage") or {}
            row: dict[str, Any] = {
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
            status = "OK" if prediction == gold else ("UNKNOWN" if prediction is None else "NG")
            print(f"[{index:03d}/{len(prepared):03d}] gold={gold:6s} pred={str(prediction):6s} {status} tokens={row['completion_tokens']} finish={row['finish_reason']}")
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, OSError, ValueError) as exc:
            row = {
                "line": line_no, "gold": gold, "prediction": None,
                "correct": False, "content": "", "finish_reason": None,
                "completion_tokens": None, "prompt_tokens": None,
                "total_tokens": None, "reasoning_content_present": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(f"[{index:03d}/{len(prepared):03d}] API ERROR: {row['error']}", file=sys.stderr)
        if args.save_transcripts:
            row["conversation"] = call_text
        rows.append(row)
        if args.delay:
            time.sleep(args.delay)

    total = len(rows)
    tp = sum(r["gold"] == "fraud" and r["prediction"] == "fraud" for r in rows)
    fp = sum(r["gold"] == "normal" and r["prediction"] == "fraud" for r in rows)
    fn = sum(r["gold"] == "fraud" and r["prediction"] != "fraud" for r in rows)
    tn = sum(r["gold"] == "normal" and r["prediction"] == "normal" for r in rows)
    unknown = sum(r["prediction"] is None for r in rows)
    correct = sum(r["prediction"] == r["gold"] for r in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = correct / total if total else 0.0
    elapsed = time.time() - started

    summary = {
        "data": str(data_path), "endpoint": args.url, "model_alias": args.model,
        "thinking_enabled": False, "max_tokens": args.max_tokens,
        "total": total, "label_counts": dict(label_counts),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "unknown_predictions": unknown, "correct": correct,
        "accuracy": accuracy, "precision_fraud": precision,
        "recall_fraud": recall, "f1_fraud": f1,
        "elapsed_seconds": elapsed,
        "mean_seconds_per_case": elapsed / total if total else None,
        "text_field_counts": dict(text_fields),
        "label_field_counts": dict(label_fields),
    }

    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    csv_fields = sorted({key for row in rows for key in row})
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(rows)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n===== 評価結果 =====")
    print(f"Accuracy : {accuracy:.4f} ({correct}/{total})")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1       : {f1:.4f}")
    print(f"TP={tp}, FP={fp}, FN={fn}, TN={tn}, unknown={unknown}")
    print(f"経過時間: {elapsed:.1f}秒 ({elapsed/total:.2f}秒/件)")
    print(f"詳細JSONL: {jsonl_path}")
    print(f"詳細CSV  : {csv_path}")
    print(f"集計JSON : {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
