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

TEXT_KEYS = (
    "text", "call_text", "transcript", "transcription", "utterance",
    "input_text", "call", "dialogue", "content", "prompt", "input",
    "電話内容", "通話内容", "本文", "文字起こし", "会話内容",
)
LABEL_KEYS = (
    "label", "gold_label", "ground_truth", "true_label", "target_label",
    "category", "class", "answer_label", "expected_label", "正解ラベル", "ラベル",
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
    # Check negative/normal concepts before the broad fraud keywords.
    normal_exact = {
        "normal", "non-fraud", "nonfraud", "legitimate", "ham", "safe",
        "negative", "正常", "非詐欺", "詐欺ではない", "一般", "一般通話",
    }
    fraud_exact = {
        "fraud", "scam", "special-fraud", "specialfraud", "詐欺", "特殊詐欺",
        "positive", "suspicious",
    }
    if s in normal_exact:
        return "normal"
    if s in fraud_exact:
        return "fraud"
    if any(x in s for x in ("non-fraud", "nonfraud", "非詐欺", "詐欺ではない", "正常")):
        return "normal"
    if any(x in s for x in ("fraud", "scam", "特殊詐欺", "詐欺")):
        return "fraud"
    return None


def _content_as_text(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict):
                t = item.get("text") or item.get("content")
                if isinstance(t, str) and t.strip():
                    parts.append(t.strip())
            elif isinstance(item, str) and item.strip():
                parts.append(item.strip())
        return "\n".join(parts) if parts else None
    if isinstance(value, dict):
        for key in ("text", "content", "transcript", "value"):
            if key in value:
                result = _content_as_text(value[key])
                if result:
                    return result
    return None


def extract_text(record: dict[str, Any], field: str | None) -> tuple[str | None, str | None]:
    if field:
        return _content_as_text(record.get(field)), field

    # Chat-format records: use the latest user message, not the assistant target.
    messages = record.get("messages")
    if isinstance(messages, list):
        for msg in reversed(messages):
            if isinstance(msg, dict) and str(msg.get("role", "")).lower() in {"user", "human"}:
                txt = _content_as_text(msg.get("content", msg.get("text")))
                if txt:
                    return txt, "messages[user].content"

    for key in TEXT_KEYS:
        if key in record:
            txt = _content_as_text(record[key])
            if txt:
                return txt, key

    # Some datasets wrap the input one level down.
    for parent in ("data", "input", "example", "call_record"):
        value = record.get(parent)
        if isinstance(value, dict):
            for key in TEXT_KEYS:
                if key in value:
                    txt = _content_as_text(value[key])
                    if txt:
                        return txt, f"{parent}.{key}"
            txt = _content_as_text(value)
            if txt:
                return txt, parent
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
    # Check common nested target containers, but avoid the actual input text.
    for parent in ("target", "output", "answer", "metadata", "labels"):
        value = record.get(parent)
        if isinstance(value, dict):
            for key in LABEL_KEYS:
                if key in value:
                    label = norm_label(value[key])
                    if label:
                        return label, f"{parent}.{key}"
            for _, child in value.items():
                label = norm_label(child)
                if label:
                    return label, parent
        else:
            label = norm_label(value)
            if label:
                return label, parent
    return None, None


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
    first = text[:300]
    if re.search(r"詐欺ではない|非詐欺|詐欺の可能性は低|詐欺とは考えにく|正常な通話", first):
        return "normal"
    if re.search(r"特殊詐欺|詐欺の疑い|詐欺の可能性が高|詐欺と判断", first):
        return "fraud"
    return None


def call_model(url: str, prompt: str, n_predict: int, timeout: int) -> tuple[str, dict[str, Any]]:
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0,
        "top_k": 1,
        "top_p": 1.0,
        "stream": False,
    }
    req = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))
    content = result.get("content", "")
    if not isinstance(content, str):
        content = str(content)
    return content, result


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

    records: list[tuple[int, dict[str, Any]]] = []
    with data_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"[ERROR] {line_no}行目のJSON解析に失敗: {exc}", file=sys.stderr)
                return 2
            if not isinstance(obj, dict):
                print(f"[ERROR] {line_no}行目がJSONオブジェクトではありません", file=sys.stderr)
                return 2
            records.append((line_no, obj))

    if args.limit > 0:
        records = records[:args.limit]
    if not records:
        print("[ERROR] 評価データが0件です", file=sys.stderr)
        return 2

    # Validate and detect schema before making API calls.
    prepared = []
    text_keys = Counter()
    label_keys = Counter()
    errors = []
    for line_no, record in records:
        text, text_key = extract_text(record, args.text_field)
        label, label_key = extract_label(record, args.label_field)
        if not text or not label:
            errors.append((line_no, list(record.keys()), text_key, label_key, bool(text), label))
        else:
            text_keys[text_key or "unknown"] += 1
            label_keys[label_key or "unknown"] += 1
            prepared.append((line_no, text, label))
    if errors:
        print("[ERROR] 入力文または正解ラベルを自動判定できない行があります。API評価は開始していません。")
        for item in errors[:5]:
            print(f"  line={item[0]}, keys={item[1]}, text_key={item[2]}, label_key={item[3]}, text_found={item[4]}, label={item[5]}")
        print("必要なら --text-field と --label-field を指定してください。値や通話本文は表示していません。")
        return 2

    labels = Counter(label for _, _, label in prepared)
    print(f"評価データ: {data_path} ({len(prepared)}件)")
    print(f"正解ラベル内訳: fraud={labels['fraud']}, normal={labels['normal']}")
    print(f"入力フィールド: {dict(text_keys)}")
    print(f"正解ラベルフィールド: {dict(label_keys)}")
    print(f"API: {args.url}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    jsonl_path = out_dir / f"predictions_{stamp}.jsonl"
    csv_path = out_dir / f"predictions_{stamp}.csv"
    summary_path = out_dir / f"summary_{stamp}.json"

    rows = []
    started = time.time()
    for i, (line_no, call_text, truth) in enumerate(prepared, 1):
        prompt = (
            "あなたは日本語の通話内容を分類する判定器です。\n"
            "次の通話内容が特殊詐欺に該当するかを判定してください。\n"
            "詐欺の勧誘・金銭要求・口座移動の指示・個人情報や認証情報の要求など、"
            "通話本文に示された事実に基づいて判断してください。\n"
            "通話内容にない事実を補ってはいけません。\n"
            "回答は必ず次のどちらか1語だけにしてください。説明は不要です。\n"
            "fraud = 特殊詐欺の疑いがある\n"
            "normal = 特殊詐欺の疑いがない\n\n"
            f"通話内容:\n{call_text}\n\n判定:"
        )
        try:
            content, raw = call_model(args.url, prompt, args.n_predict, args.timeout)
            prediction = parse_prediction(content)
            predicted_tokens = raw.get("tokens_predicted")
            row = {
                "line": line_no,
                "gold": truth,
                "prediction": prediction,
                "correct": prediction == truth,
                "content": content,
                "tokens_predicted": predicted_tokens,
                "prompt_tokens": raw.get("tokens_evaluated"),
                "prompt_per_second": (raw.get("timings") or {}).get("prompt_per_second"),
                "generation_per_second": (raw.get("timings") or {}).get("predicted_per_second"),
                "truncated": raw.get("truncated", False),
            }
            print(f"[{i:03d}/{len(prepared):03d}] gold={truth:6s} pred={str(prediction):6s} {'OK' if prediction == truth else 'NG'}")
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            row = {"line": line_no, "gold": truth, "prediction": None, "correct": False, "error": str(exc)}
            print(f"[{i:03d}/{len(prepared):03d}] API ERROR: {exc}", file=sys.stderr)
        rows.append(row)
        if args.delay:
            time.sleep(args.delay)

    total = len(rows)
    tp = sum(r.get("gold") == "fraud" and r.get("prediction") == "fraud" for r in rows)
    fp = sum(r.get("gold") == "normal" and r.get("prediction") == "fraud" for r in rows)
    fn = sum(r.get("gold") == "fraud" and r.get("prediction") != "fraud" for r in rows)
    tn = sum(r.get("gold") == "normal" and r.get("prediction") == "normal" for r in rows)
    unknown = sum(r.get("prediction") is None for r in rows)
    correct = sum(bool(r.get("correct")) for r in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = correct / total if total else 0.0
    elapsed = time.time() - started
    summary = {
        "data": str(data_path), "endpoint": args.url, "total": total,
        "label_counts": dict(labels), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "unknown_predictions": unknown, "accuracy": accuracy,
        "precision_fraud": precision, "recall_fraud": recall, "f1_fraud": f1,
        "elapsed_seconds": elapsed,
        "mean_seconds_per_case": elapsed / total if total else None,
        "text_field_counts": dict(text_keys), "label_field_counts": dict(label_keys),
    }

    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    csv_fields = sorted({key for row in rows for key in row.keys()})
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
