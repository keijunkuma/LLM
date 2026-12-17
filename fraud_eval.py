#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""特殊詐欺判定の評価用共通処理と、llama-cpp-pythonによる運用想定評価。

前半: evaluate.py などから import する共通処理（旧 fraud_eval_common.py）
後半: 単体実行できる運用想定評価（旧 fraud_call_eval.py）

    python fraud_eval.py --mode smoke
    python fraud_eval.py --mode benchmark --test-jsonl <file.jsonl>
    python fraud_eval.py --mode transcript --transcript <file.txt>

llama-cpp-python はモデル読み込み時にだけ import するため、
共通処理だけを使う場合は不要。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable
from urllib.request import Request, urlopen


if TYPE_CHECKING:  # llama_cpp は load_llm() 内で遅延 import する
    from llama_cpp import Llama


# ============================================================================
# 共通処理: データ読み込み・ラベル判定・指標・出力（旧 fraud_eval_common.py）
# ============================================================================
# Shared helpers for the fraud/normal binary evaluation scripts.
#
# Used by ``python evaluate.py q6k-http`` and ``python evaluate.py q6k-chat``:
#
# - reading a JSONL evaluation dataset
# - detecting the call-text / gold-label fields of each record
# - calling a llama.cpp HTTP endpoint
# - computing fraud-class metrics
# - writing predictions (JSONL/CSV) and the summary JSON
#
# Only the Python standard library is used.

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


# ============================================================================
# call-eval: llama-cpp-pythonによる運用想定評価（旧 fraud_call_eval.py）
# ============================================================================
# Operational-style evaluation for Qwen3.5 GGUF fraud detection using llama-cpp-python.
#
# Modes:
#   transcript: run a 5-minute transcript once at the end and optionally at cumulative checkpoints.
#   benchmark: evaluate a JSONL dataset and save per-example outputs plus summary metrics.
#
# The script does not persist raw transcript text by default (privacy-by-default).

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_Q4 = Path.home() / "tokushusagi/model/Qwen3.5-4B-Base.Q4_K_M.gguf"
DEFAULT_BASE_F16 = Path.home() / "tokushusagi/model/Qwen3.5-4B-Base.F16.gguf"
DEFAULT_LORA = Path.home() / "tokushusagi/model/Qwen3.5-4B-Base-lora-f16.gguf"
DEFAULT_TEST_JSONL = SCRIPT_DIR / "data/independent_fraud_evaluation_qwen35.jsonl"
DEFAULT_OUT = SCRIPT_DIR / "results"

PROMPT_HEADER = (
    "次の電話会話について、会話全体の文脈から特殊詐欺の疑いを評価してください。"
    "会話の一部の場合は、現時点で分かる情報に基づいて判断してください。"
    "断定できない場合は判断保留にしてください。次の形式で簡潔に回答してください。\n"
    "判定: 特殊詐欺の疑いが高い／現時点では判断保留／特殊詐欺の疑いは低い\n"
    "割合: 特殊詐欺である可能性の目安を0〜100%で記載\n"
    "理由: 会話中の具体的な根拠を説明\n\n"
    "【電話会話】\n"
)

LABEL_FRAUD = "fraud"
LABEL_NON_FRAUD = "non_fraud"
LABEL_HOLD = "hold"
LABEL_UNKNOWN = "unknown"

TIMESTAMP_RE = re.compile(r"^\s*\[(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?\]\s*(.*)$")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def check_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{description}が見つかりません: {path}\n実際のパスを指定してください。")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    check_file(path, "JSONL")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONLの{line_no}行目が不正です: {exc}") from exc
            if not isinstance(row, dict) or not isinstance(row.get("messages"), list):
                raise ValueError(f"JSONLの{line_no}行目に messages 配列がありません。")
            rows.append(row)
    if not rows:
        raise ValueError(f"JSONLにデータがありません: {path}")
    return rows


def make_user_prompt(transcript: str) -> str:
    return PROMPT_HEADER + transcript.strip()


def extract_transcript_from_eval_row(row: dict[str, Any]) -> str:
    """Keep the original user prompt unchanged for fair dataset evaluation."""
    messages = row.get("messages", [])
    for msg in messages:
        if msg.get("role") == "user" and isinstance(msg.get("content"), str):
            return msg["content"]
    raise ValueError(f"{row.get('id', '(idなし)')}: user messageがありません。")


def clean_model_text(text: str) -> str:
    # Remove reasoning blocks from stored/displayed answers if the backend emits them.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = text.replace("<think>", "").replace("</think>", "")
    text = re.sub(r"<\|[^|]+\|>", "", text)
    return text.strip()


def parse_prediction(text: str) -> tuple[str, int | None, str]:
    """Parse the trained answer format: 判定 / 割合 / 理由."""
    cleaned = clean_model_text(text)
    label_match = re.search(r"判定\s*[:：]\s*([^\n\r]+)", cleaned)
    label_line = label_match.group(1).strip() if label_match else cleaned.splitlines()[0].strip() if cleaned else ""
    # Match explicit hold first, then low/non-fraud, then high/fraud.
    if any(s in label_line for s in ("判断保留", "保留", "不明", "判断できない")):
        label = LABEL_HOLD
    elif any(s in label_line for s in ("疑いは低い", "非詐欺", "詐欺ではない", "可能性は低い", "低リスク")):
        label = LABEL_NON_FRAUD
    elif any(s in label_line for s in ("疑いが高い", "詐欺の疑いが高", "特殊詐欺", "詐欺", "高リスク")):
        label = LABEL_FRAUD
    else:
        low = label_line.lower()
        if "non_fraud" in low or "non-fraud" in low:
            label = LABEL_NON_FRAUD
        elif "fraud" in low:
            label = LABEL_FRAUD
        elif "hold" in low or "uncertain" in low:
            label = LABEL_HOLD
        else:
            label = LABEL_UNKNOWN

    score_match = re.search(r"(?:割合|リスクスコア|詐欺(?:である)?可能性)\s*[:：]\s*(\d{1,3})\s*%?", cleaned)
    score: int | None = None
    if score_match:
        score = max(0, min(100, int(score_match.group(1))))

    reason_match = re.search(r"理由\s*[:：]\s*(.*)", cleaned, flags=re.DOTALL)
    reason = reason_match.group(1).strip() if reason_match else ""
    # Avoid writing an entire malformed answer as a reason if label/score was not parsed.
    reason = reason[:1200]
    return label, score, reason


def timestamp_seconds(line: str) -> int | None:
    m = TIMESTAMP_RE.match(line)
    if not m:
        return None
    minutes, seconds = int(m.group(1)), int(m.group(2))
    return minutes * 60 + seconds


def transcript_checkpoints(
    transcript: str, checkpoint_seconds: int = 60, chunk_turns: int = 8
) -> list[tuple[str, str, int]]:
    """Return (checkpoint label, cumulative transcript, number of lines).

    Timestamp format: [MM:SS] 発信者: ...
    Timestamped transcripts are accumulated by `checkpoint_seconds`; untimestamped
    transcripts are accumulated by `chunk_turns` lines. Each checkpoint re-evaluates
    the complete prefix, not an isolated fragment, to preserve dialogue context.
    """
    lines = [line.strip() for line in transcript.splitlines() if line.strip()]
    if not lines:
        raise ValueError("文字起こしが空です。")

    stamps = [timestamp_seconds(line) for line in lines]
    all_timestamped = all(s is not None for s in stamps)
    checkpoints: list[tuple[str, str, int]] = []

    if all_timestamped:
        times = [int(s) for s in stamps if s is not None]
        last_sec = max(times)
        boundaries = list(range(checkpoint_seconds, last_sec + 1, checkpoint_seconds))
        if not boundaries or boundaries[-1] < last_sec:
            boundaries.append(last_sec)
        prev_count = 0
        for boundary in boundaries:
            count = sum(1 for s in times if s <= boundary)
            if count == prev_count:
                continue
            prefix = "\n".join(lines[:count])
            checkpoints.append((f"{boundary // 60:02d}:{boundary % 60:02d}", prefix, count))
            prev_count = count
        if checkpoints and checkpoints[-1][2] != len(lines):
            checkpoints.append((f"{last_sec // 60:02d}:{last_sec % 60:02d} (final)", "\n".join(lines), len(lines)))
    else:
        # No timestamps: each input line should be one speaker turn.
        for end in range(chunk_turns, len(lines) + chunk_turns, chunk_turns):
            count = min(end, len(lines))
            if checkpoints and checkpoints[-1][2] == count:
                continue
            checkpoints.append((f"turn_{count}", "\n".join(lines[:count]), count))
            if count == len(lines):
                break
        if not checkpoints or checkpoints[-1][2] < len(lines):
            checkpoints.append((f"turn_{len(lines)} (final)", "\n".join(lines), len(lines)))

    # Ensure a full-call final checkpoint exactly once.
    if not checkpoints or checkpoints[-1][2] != len(lines):
        checkpoints.append(("final", "\n".join(lines), len(lines)))
    return checkpoints


def load_llm(
    model_path: Path,
    lora_path: Path | None,
    n_ctx: int,
    n_gpu_layers: int,
    n_batch: int,
    n_threads: int,
    verbose: bool,
) -> Llama:
    try:
        from llama_cpp import Llama
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "llama-cpp-python がこのPython環境にありません。README_ja.mdの環境構築手順を確認してください。"
        ) from exc

    check_file(model_path, "Base GGUF")
    kwargs: dict[str, Any] = {
        "model_path": str(model_path),
        "n_ctx": n_ctx,
        "n_gpu_layers": n_gpu_layers,
        "n_batch": n_batch,
        "n_threads": n_threads,
        # Do not force a generic chat_format: use GGUF tokenizer.chat_template metadata.
        "verbose": verbose,
    }
    if lora_path is not None:
        check_file(lora_path, "LoRA GGUF")
        kwargs["lora_path"] = str(lora_path)
        kwargs["lora_scale"] = 1.0
    try:
        llm = Llama(**kwargs)
    except Exception as exc:
        msg = str(exc)
        if "unknown model architecture" in msg.lower() or "qwen35" in msg.lower():
            raise RuntimeError(
                "このllama-cpp-pythonの内蔵llama.cppがQwen3.5に未対応の可能性があります。"
                "Qwen3.5対応の新しいllama-cpp-pythonをCUDA有効でビルドした専用venvで試してください。"
            ) from exc
        if lora_path is not None:
            raise RuntimeError(
                f"LoRAの読み込み／適用に失敗しました: {lora_path}\n"
                "LoRAとBaseの元チェックポイントが一致しているか、GGUFのLoRA変換が正しいか確認してください。\n"
                f"元エラー: {exc}"
            ) from exc
        raise
    return llm


def infer_one(llm: Llama, user_content: str, max_tokens: int, seed: int) -> dict[str, Any]:
    started = time.perf_counter()
    response = llm.create_chat_completion(
        messages=[{"role": "user", "content": user_content}],
        temperature=0.0,
        top_p=1.0,
        max_tokens=max_tokens,
        seed=seed,
        repeat_penalty=1.03,
    )
    elapsed = time.perf_counter() - started
    raw = response["choices"][0].get("message", {}).get("content", "") or ""
    display_text = clean_model_text(raw)
    label, score, reason = parse_prediction(display_text)
    usage = response.get("usage", {}) or {}
    return {
        "predicted_label": label,
        "risk_score": score,
        "reason": reason,
        "response": display_text,
        "elapsed_sec": round(elapsed, 4),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "finish_reason": response.get("choices", [{}])[0].get("finish_reason"),
    }


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    if len(sorted_values) == 1:
        return round(sorted_values[0], 4)
    pos = (len(sorted_values) - 1) * p
    lo = math.floor(pos)
    hi = math.ceil(pos)
    value = sorted_values[lo] if lo == hi else sorted_values[lo] * (hi - pos) + sorted_values[hi] * (pos - lo)
    return round(value, 4)


def metrics_for_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    complete = [r for r in rows if r.get("set_type") == "complete" and r.get("gold_label") in (LABEL_FRAUD, LABEL_NON_FRAUD)]
    partial = [r for r in rows if r.get("set_type") == "partial"]
    tp = sum(r.get("gold_label") == LABEL_FRAUD and r.get("predicted_label") == LABEL_FRAUD for r in complete)
    fp = sum(r.get("gold_label") == LABEL_NON_FRAUD and r.get("predicted_label") == LABEL_FRAUD for r in complete)
    actual_fraud = sum(r.get("gold_label") == LABEL_FRAUD for r in complete)
    actual_non = sum(r.get("gold_label") == LABEL_NON_FRAUD for r in complete)
    fn = actual_fraud - tp
    tn = actual_non - fp
    pred_non = sum(r.get("gold_label") == LABEL_NON_FRAUD and r.get("predicted_label") == LABEL_NON_FRAUD for r in complete)
    hold_count = sum(r.get("predicted_label") == LABEL_HOLD for r in complete)
    unknown_count = sum(r.get("predicted_label") == LABEL_UNKNOWN for r in complete)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / actual_fraud if actual_fraud else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + pred_non) / len(complete) if complete else 0.0
    fpr = fp / actual_non if actual_non else 0.0
    fnr = fn / actual_fraud if actual_fraud else 0.0
    # If the deployment treats HOLD as a request for human review / caution,
    # count HOLD as an actionable intervention, reported separately from strict recall.
    action_tp = sum(r.get("gold_label") == LABEL_FRAUD and r.get("predicted_label") in (LABEL_FRAUD, LABEL_HOLD) for r in complete)
    action_recall = action_tp / actual_fraud if actual_fraud else 0.0
    latencies = [float(r["elapsed_sec"]) for r in rows if r.get("elapsed_sec") is not None]
    partial_holds = sum(r.get("predicted_label") == LABEL_HOLD for r in partial)
    partial_high = sum(r.get("predicted_label") == LABEL_FRAUD for r in partial)
    scores = [r["risk_score"] for r in rows if isinstance(r.get("risk_score"), int)]
    return {
        "n_total": len(rows),
        "n_complete": len(complete),
        "n_partial": len(partial),
        "complete_confusion_counts": {
            "true_fraud_pred_fraud": int(tp),
            "true_fraud_pred_not_fraud_or_hold": int(fn),
            "true_nonfraud_pred_fraud": int(fp),
            "true_nonfraud_pred_nonfraud_or_hold": int(tn),
            "predicted_hold_on_complete": int(hold_count),
            "unparsed_on_complete": int(unknown_count),
        },
        "complete_accuracy_strict": round(accuracy, 4),
        "fraud_precision_strict": round(precision, 4),
        "fraud_recall_strict": round(recall, 4),
        "fraud_f1_strict": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate_strict": round(fnr, 4),
        "fraud_recall_if_hold_triggers_manual_review": round(action_recall, 4),
        "hold_rate_on_complete": round(hold_count / len(complete), 4) if complete else None,
        "partial_expected_hold_rate": round(partial_holds / len(partial), 4) if partial else None,
        "partial_predicted_fraud_count": int(partial_high),
        "mean_reported_risk_score_not_calibrated_probability": round(statistics.mean(scores), 2) if scores else None,
        "latency_mean_sec": round(statistics.mean(latencies), 4) if latencies else None,
        "latency_p50_sec": percentile(latencies, 0.50),
        "latency_p95_sec": percentile(latencies, 0.95),
        "total_inference_sec": round(sum(latencies), 4),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    # Stable column order: preferred fields first, then any additional fields.
    preferred = [
        "condition", "case_id", "set_type", "gold_label", "predicted_label", "risk_score",
        "reason", "checkpoint", "transcript_lines", "transcript_chars", "elapsed_sec",
        "prompt_tokens", "completion_tokens", "finish_reason", "response",
    ]
    keys = [k for k in preferred if any(k in r for r in rows)]
    keys += [k for k in rows[0].keys() if k not in keys]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark(args: argparse.Namespace) -> None:
    test_path = Path(args.test_jsonl).expanduser().resolve()
    data = load_jsonl(test_path)
    model_conditions = [("base_q4", Path(args.base_q4).expanduser().resolve(), None)]
    model_conditions.append(("lora_q4", Path(args.base_q4).expanduser().resolve(), Path(args.lora).expanduser().resolve()))
    if args.include_f16:
        model_conditions.append(("base_f16", Path(args.base_f16).expanduser().resolve(), None))
        model_conditions.append(("lora_f16", Path(args.base_f16).expanduser().resolve(), Path(args.lora).expanduser().resolve()))

    all_rows: list[dict[str, Any]] = []
    condition_errors: dict[str, str] = {}
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Test dataset: {test_path}\nCases: {len(data)}")
    print(f"Conditions: {', '.join(name for name, _, _ in model_conditions)}")
    for condition, model_path, lora_path in model_conditions:
        print(f"\nLoading {condition}: {model_path}" + (f" + {lora_path}" if lora_path else " (no LoRA)"))
        try:
            llm = load_llm(model_path, lora_path, args.n_ctx, args.n_gpu_layers, args.n_batch, args.n_threads, args.verbose)
        except Exception as exc:
            condition_errors[condition] = f"{type(exc).__name__}: {exc}"
            print(f"  WARNING: {condition}を読み込めませんでした: {exc}", file=sys.stderr)
            continue
        try:
            for i, item in enumerate(data, 1):
                content = extract_transcript_from_eval_row(item)
                try:
                    result = infer_one(llm, content, args.max_tokens, args.seed)
                except Exception as exc:
                    result = {
                        "predicted_label": LABEL_UNKNOWN,
                        "risk_score": None,
                        "reason": f"INFERENCE_ERROR: {type(exc).__name__}: {exc}",
                        "response": "",
                        "elapsed_sec": None,
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "finish_reason": "error",
                    }
                row = {
                    "condition": condition,
                    "case_id": item.get("id", f"case_{i:03d}"),
                    "set_type": item.get("set_type", "unknown"),
                    "gold_label": item.get("gold_label", "unknown"),
                    **result,
                }
                all_rows.append(row)
                if i == 1 or i % 10 == 0 or i == len(data):
                    print(f"  {condition}: {i}/{len(data)} | last={row['predicted_label']} | {row['elapsed_sec']} sec")
        finally:
            del llm
            try:
                import gc
                gc.collect()
            except Exception:
                pass
        # Save partial progress so a later condition failure does not lose completed runs.
        write_csv(out_dir / "benchmark_predictions.csv", all_rows)

    pred_path = out_dir / "benchmark_predictions.csv"
    write_csv(pred_path, all_rows)
    summary: dict[str, Any] = {
        "created_at": utc_now(),
        "test_jsonl": str(test_path),
        "notice": "Test cases are synthetic; these metrics are pipeline-development indicators, not real-world performance estimates.",
        "settings": {
            "n_ctx": args.n_ctx,
            "n_gpu_layers": args.n_gpu_layers,
            "temperature": 0.0,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
        },
        "conditions": {},
        "condition_errors": condition_errors,
    }
    for condition, _, _ in model_conditions:
        subset = [r for r in all_rows if r["condition"] == condition]
        if subset:
            summary["conditions"][condition] = metrics_for_rows(subset)
    summary_path = out_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {pred_path}\nSaved: {summary_path}")
    print(json.dumps(summary["conditions"], ensure_ascii=False, indent=2))


def run_transcript(args: argparse.Namespace) -> None:
    transcript_path = Path(args.transcript).expanduser().resolve()
    check_file(transcript_path, "文字起こしファイル")
    transcript = transcript_path.read_text(encoding="utf-8-sig")
    checkpoints = transcript_checkpoints(transcript, args.checkpoint_seconds, args.chunk_turns)
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model_conditions = [("base_q4", Path(args.base_q4).expanduser().resolve(), None)]
    model_conditions.append(("lora_q4", Path(args.base_q4).expanduser().resolve(), Path(args.lora).expanduser().resolve()))
    if args.include_f16:
        model_conditions.append(("base_f16", Path(args.base_f16).expanduser().resolve(), None))
        model_conditions.append(("lora_f16", Path(args.base_f16).expanduser().resolve(), Path(args.lora).expanduser().resolve()))

    all_rows: list[dict[str, Any]] = []
    condition_errors: dict[str, str] = {}
    print(f"Transcript file: {transcript_path}")
    print(f"Non-empty lines: {len([x for x in transcript.splitlines() if x.strip()])}")
    print(f"Cumulative checkpoints: {len(checkpoints)}")
    print("Raw transcript will not be saved to the results file.")

    for condition, model_path, lora_path in model_conditions:
        print(f"\nLoading {condition}: {model_path}" + (f" + {lora_path}" if lora_path else " (no LoRA)"))
        try:
            llm = load_llm(model_path, lora_path, args.n_ctx, args.n_gpu_layers, args.n_batch, args.n_threads, args.verbose)
        except Exception as exc:
            condition_errors[condition] = f"{type(exc).__name__}: {exc}"
            print(f"  WARNING: {condition}を読み込めませんでした: {exc}", file=sys.stderr)
            continue
        try:
            for checkpoint, prefix, line_count in checkpoints:
                try:
                    result = infer_one(llm, make_user_prompt(prefix), args.max_tokens, args.seed)
                except Exception as exc:
                    result = {
                        "predicted_label": LABEL_UNKNOWN,
                        "risk_score": None,
                        "reason": f"INFERENCE_ERROR: {type(exc).__name__}: {exc}",
                        "response": "",
                        "elapsed_sec": None,
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "finish_reason": "error",
                    }
                row = {
                    "condition": condition,
                    "case_id": transcript_path.stem,
                    "set_type": "real_transcript_input",
                    "checkpoint": checkpoint,
                    "transcript_lines": line_count,
                    "transcript_chars": len(prefix),
                    **result,
                }
                all_rows.append(row)
                score_text = f"{result['risk_score']}%" if result["risk_score"] is not None else "N/A"
                print(f"  {condition} @ {checkpoint}: {result['predicted_label']} ({score_text}), {result['elapsed_sec']} sec")
        finally:
            del llm
            import gc
            gc.collect()
        write_csv(out_dir / f"transcript_predictions_{transcript_path.stem}.csv", all_rows)

    pred_path = out_dir / f"transcript_predictions_{transcript_path.stem}.csv"
    write_csv(pred_path, all_rows)
    summary: dict[str, Any] = {
        "created_at": utc_now(),
        "transcript_file_name": transcript_path.name,
        "transcript_chars": len(transcript),
        "transcript_lines": len([x for x in transcript.splitlines() if x.strip()]),
        "checkpoints": [
            {"checkpoint": name, "lines": n, "chars": len(prefix)}
            for name, prefix, n in checkpoints
        ],
        "conditions": {},
        "condition_errors": condition_errors,
        "privacy": "Raw transcript content is not saved in the result CSV/JSON. Keep the original transcript in a controlled location.",
    }
    for condition, _, _ in model_conditions:
        subset = [r for r in all_rows if r["condition"] == condition]
        if not subset:
            continue
        summary["conditions"][condition] = {
            "n_checkpoints": len(subset),
            "final_prediction": subset[-1]["predicted_label"] if subset else None,
            "final_score": subset[-1]["risk_score"] if subset else None,
            "mean_latency_sec": round(statistics.mean([r["elapsed_sec"] for r in subset if r["elapsed_sec"] is not None]), 4) if any(r["elapsed_sec"] is not None for r in subset) else None,
            "p95_latency_sec": percentile([r["elapsed_sec"] for r in subset if r["elapsed_sec"] is not None], 0.95),
            "first_high_suspicion_checkpoint": next((r["checkpoint"] for r in subset if r["predicted_label"] == LABEL_FRAUD), None),
        }
    summary_path = out_dir / f"transcript_summary_{transcript_path.stem}.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {pred_path}\nSaved: {summary_path}")
    print(json.dumps(summary["conditions"], ensure_ascii=False, indent=2))


def run_smoke(args: argparse.Namespace) -> None:
    path = Path(args.base_q4).expanduser().resolve()
    llm = load_llm(path, None, args.n_ctx, args.n_gpu_layers, args.n_batch, args.n_threads, True)
    try:
        prompt = make_user_prompt(
            "発信者: 市役所の担当です。還付手続きについて確認があります。\n"
            "受信者: 通知が届いていません。窓口で確認できますか。\n"
            "発信者: 窓口では間に合いません。近くのATMへ行き、私の指示どおり操作してください。"
        )
        result = infer_one(llm, prompt, args.max_tokens, args.seed)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        del llm


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Qwen3.5 GGUF + llama-cpp-python phone scam evaluation")
    parser.add_argument("--mode", choices=("smoke", "transcript", "benchmark"), default="smoke")
    parser.add_argument("--base-q4", default=str(DEFAULT_BASE_Q4), help="Base Q4_K_M GGUF path")
    parser.add_argument("--base-f16", default=str(DEFAULT_BASE_F16), help="Base F16 GGUF path (optional comparison)")
    parser.add_argument("--lora", default=str(DEFAULT_LORA), help="LoRA adapter GGUF path")
    parser.add_argument("--include-f16", action="store_true", help="Add F16 Base and F16+LoRA conditions")
    parser.add_argument("--test-jsonl", default=str(DEFAULT_TEST_JSONL), help="Independent evaluation JSONL")
    parser.add_argument("--transcript", help="5-minute transcript .txt for --mode transcript")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT), help="Output folder")
    parser.add_argument("--n-ctx", type=int, default=8192)
    parser.add_argument("--n-gpu-layers", type=int, default=-1, help="Use -1 to offload all supported layers")
    parser.add_argument("--n-batch", type=int, default=512)
    parser.add_argument("--n-threads", type=int, default=min(16, max(4, (os_cpu_count() or 8) // 2)))
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-seconds", type=int, default=60, help="Checkpoint interval for timestamped transcript")
    parser.add_argument("--chunk-turns", type=int, default=8, help="Checkpoint interval in speaker turns if timestamps are absent")
    parser.add_argument("--verbose", action="store_true", help="Print llama.cpp model/chat-template metadata")
    return parser


def os_cpu_count() -> int | None:
    import os
    return os.cpu_count()


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.mode == "transcript":
        if not args.transcript:
            parser.error("--mode transcript では --transcript path/to/call_5min.txt が必要です。")
        run_transcript(args)
    elif args.mode == "benchmark":
        run_benchmark(args)
    else:
        run_smoke(args)
    return 0


def fraud_call_eval_entry() -> int:
    try:
        return main()
    except KeyboardInterrupt:
        print("\n中断されました。途中までの結果CSVが存在する場合は利用できます。", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


# ============================================================================
# エントリーポイント
# ============================================================================

if __name__ == "__main__":
    raise SystemExit(fraud_call_eval_entry())
