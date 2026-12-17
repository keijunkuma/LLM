"""Shared helpers for the fraud/normal binary evaluation scripts.

Used by ``evaluate_q6k_http.py`` and ``evaluate_q6k_chat_http.py``:

- reading a JSONL evaluation dataset
- detecting the call-text / gold-label fields of each record
- calling a llama.cpp HTTP endpoint
- computing fraud-class metrics
- writing predictions (JSONL/CSV) and the summary JSON

Only the Python standard library is used.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable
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

_NORMAL_EXACT = frozenset({
    "normal", "non-fraud", "nonfraud", "legitimate", "ham", "safe",
    "negative", "正常", "非詐欺", "詐欺ではない", "一般", "一般通話",
})
_FRAUD_EXACT = frozenset({
    "fraud", "scam", "special-fraud", "specialfraud", "詐欺", "特殊詐欺",
    "positive", "suspicious",
})
_NORMAL_SUBSTRINGS = ("non-fraud", "nonfraud", "非詐欺", "詐欺ではない", "正常")
_FRAUD_SUBSTRINGS = ("fraud", "scam", "特殊詐欺", "詐欺")

# Japanese fallbacks for models that ignore the one-word output instruction.
_JA_NORMAL_PATTERN = re.compile(r"詐欺ではない|非詐欺|詐欺の可能性は低|詐欺とは考えにく|正常な通話")
_JA_FRAUD_PATTERN = re.compile(r"特殊詐欺|詐欺の疑い|詐欺の可能性が高|詐欺と判断")


# ---------------------------------------------------------------------------
# Labels and text fields
# ---------------------------------------------------------------------------

def norm_label(value: Any) -> str | None:
    """Normalize a gold label / model answer to ``"fraud"``, ``"normal"`` or ``None``."""
    if value is None:
        return None
    if isinstance(value, bool):
        return "fraud" if value else "normal"
    if isinstance(value, (int, float)):
        if value == 1:
            return "fraud"
        if value == 0:
            return "normal"
    s = re.sub(r"[\s_]+", "-", str(value).strip().lower())
    # Check negative/normal concepts before the broad fraud keywords.
    if s in _NORMAL_EXACT:
        return "normal"
    if s in _FRAUD_EXACT:
        return "fraud"
    if any(x in s for x in _NORMAL_SUBSTRINGS):
        return "normal"
    if any(x in s for x in _FRAUD_SUBSTRINGS):
        return "fraud"
    return None


def japanese_fallback_label(text: str) -> str | None:
    """Guess a label from Japanese prose, checking negations first."""
    if _JA_NORMAL_PATTERN.search(text):
        return "normal"
    if _JA_FRAUD_PATTERN.search(text):
        return "fraud"
    return None


def as_text(value: Any) -> str | None:
    """Flatten a string, a list of strings/turns, or a dict into stripped text."""
    if isinstance(value, str):
        return value.strip() or None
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


def extract_text(record: dict[str, Any], field_name: str | None) -> tuple[str | None, str | None]:
    """Return ``(call_text, field_used)`` for a dataset record."""
    if field_name:
        return as_text(record.get(field_name)), field_name

    # Chat-format records: use the latest user message, not the assistant target.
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

    # Some datasets wrap the input one level down.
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


def extract_label(
    record: dict[str, Any],
    field_name: str | None,
    *,
    scan_nested_values: bool = False,
) -> tuple[str | None, str | None]:
    """Return ``(gold_label, field_used)`` for a dataset record.

    ``scan_nested_values`` additionally accepts any value inside a nested
    target container (e.g. ``{"target": {"answer": "fraud"}}``).
    """
    if field_name:
        return norm_label(record.get(field_name)), field_name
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
            if scan_nested_values:
                for child in value.values():
                    label = norm_label(child)
                    if label:
                        return label, parent
        else:
            label = norm_label(value)
            if label:
                return label, parent
    return None, None


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

class DatasetError(ValueError):
    """Raised when the evaluation dataset cannot be used."""


@dataclass
class PreparedDataset:
    items: list[tuple[int, str, str]]  # (line_no, call_text, gold_label)
    text_fields: Counter = field(default_factory=Counter)
    label_fields: Counter = field(default_factory=Counter)

    @property
    def label_counts(self) -> Counter:
        return Counter(label for _, _, label in self.items)


def load_jsonl_records(path: Path) -> list[tuple[int, dict[str, Any]]]:
    """Read ``(line_no, record)`` pairs, skipping blank lines.

    Raises ``DatasetError`` (or ``OSError``) on a malformed line.
    """
    records: list[tuple[int, dict[str, Any]]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"{line_no}行目のJSON解析に失敗: {exc}") from exc
            if not isinstance(obj, dict):
                raise DatasetError(f"{line_no}行目がJSONオブジェクトではありません")
            records.append((line_no, obj))
    return records


def prepare_dataset(
    records: Iterable[tuple[int, dict[str, Any]]],
    text_field: str | None,
    label_field: str | None,
    *,
    scan_nested_label_values: bool = False,
) -> tuple[PreparedDataset, list[tuple]]:
    """Extract text and gold label for every record.

    Returns the prepared dataset and a list of per-line errors
    ``(line_no, keys, text_key, label_key, text_found, label)``.
    The error tuples never contain the call transcript itself.
    """
    dataset = PreparedDataset(items=[])
    errors: list[tuple] = []
    for line_no, record in records:
        text, text_key = extract_text(record, text_field)
        label, label_key = extract_label(record, label_field, scan_nested_values=scan_nested_label_values)
        if not text or not label:
            errors.append((line_no, list(record.keys()), text_key, label_key, bool(text), label))
            continue
        dataset.items.append((line_no, text, label))
        dataset.text_fields[text_key or "unknown"] += 1
        dataset.label_fields[label_key or "unknown"] += 1
    return dataset, errors


def format_dataset_error(item: tuple) -> str:
    return (
        f"line={item[0]}, keys={item[1]}, text_key={item[2]}, "
        f"label_key={item[3]}, text_found={item[4]}, label={item[5]}"
    )


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    """POST ``payload`` as JSON and return the decoded JSON response."""
    request = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# Metrics and output
# ---------------------------------------------------------------------------

def binary_metrics(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Fraud-positive confusion matrix and scores from rows with ``gold``/``prediction``."""
    rows = list(rows)
    total = len(rows)
    tp = sum(r.get("gold") == "fraud" and r.get("prediction") == "fraud" for r in rows)
    fp = sum(r.get("gold") == "normal" and r.get("prediction") == "fraud" for r in rows)
    fn = sum(r.get("gold") == "fraud" and r.get("prediction") != "fraud" for r in rows)
    tn = sum(r.get("gold") == "normal" and r.get("prediction") == "normal" for r in rows)
    unknown = sum(r.get("prediction") is None for r in rows)
    correct = sum(r.get("prediction") == r.get("gold") for r in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "total": total, "correct": correct,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn, "unknown_predictions": unknown,
        "accuracy": correct / total if total else 0.0,
        "precision_fraud": precision, "recall_fraud": recall, "f1_fraud": f1,
    }


@dataclass
class OutputPaths:
    jsonl: Path
    csv: Path
    summary: Path

    @classmethod
    def timestamped(cls, out_dir: Path) -> "OutputPaths":
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return cls(
            jsonl=out_dir / f"predictions_{stamp}.jsonl",
            csv=out_dir / f"predictions_{stamp}.csv",
            summary=out_dir / f"summary_{stamp}.json",
        )


def write_results(paths: OutputPaths, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    with paths.jsonl.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    csv_fields = sorted({key for row in rows for key in row})
    with paths.csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(rows)
    paths.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def print_report(metrics: dict[str, Any], elapsed: float, paths: OutputPaths) -> None:
    total = metrics["total"]
    print("\n===== 評価結果 =====")
    print(f"Accuracy : {metrics['accuracy']:.4f} ({metrics['correct']}/{total})")
    print(f"Precision: {metrics['precision_fraud']:.4f}")
    print(f"Recall   : {metrics['recall_fraud']:.4f}")
    print(f"F1       : {metrics['f1_fraud']:.4f}")
    print(
        f"TP={metrics['TP']}, FP={metrics['FP']}, FN={metrics['FN']}, "
        f"TN={metrics['TN']}, unknown={metrics['unknown_predictions']}"
    )
    print(f"経過時間: {elapsed:.1f}秒 ({elapsed/total:.2f}秒/件)")
    print(f"詳細JSONL: {paths.jsonl}")
    print(f"詳細CSV  : {paths.csv}")
    print(f"集計JSON : {paths.summary}")
