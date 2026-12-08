#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Local Embedding RAG evaluation for Qwen3.5-4B ZenSagi served by llama-server.

Default paths/behavior are aligned with the previous evaluate_q6k_rag.py:
  dataset:       test_mixed_eval.jsonl
  knowledge:     rag/rag_knowledge_base.jsonl
  API:           http://127.0.0.1:18082/v1/chat/completions
  fields:        conversation / gold_label
  modes:         both (no-RAG and RAG)
  output:        JSONL, CSV, summary JSON

Install:
  pip install -U sentence-transformers numpy requests

First run downloads intfloat/multilingual-e5-base.
For fully offline runs after the model has been cached, use --offline.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_DIR / "test_mixed_eval.jsonl"
DEFAULT_KB = PROJECT_DIR / "rag" / "rag_knowledge_base.jsonl"
DEFAULT_OUTPUT = PROJECT_DIR / "results" / "eval_q6k_rag_embedding"
DEFAULT_API = "http://127.0.0.1:18082/v1/chat/completions"
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-base"


def log(message: str) -> None:
    print(message, flush=True)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path} の {line_no} 行目がJSONとして不正です: {e}") from e
            if isinstance(item, dict):
                item["_source_line"] = line_no
                rows.append(item)
    return rows


def normalize_label(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip().lower()
    aliases = {
        "fraud": "fraud", "詐欺": "fraud", "特殊詐欺": "fraud",
        "normal": "normal", "非詐欺": "normal", "正常": "normal",
        "non-fraud": "normal", "non_fraud": "normal", "legitimate": "normal",
    }
    return aliases.get(s)


def get_text_field(row: dict[str, Any], requested: str | None) -> str | None:
    candidates = [requested] if requested else []
    candidates += [
        "conversation", "text", "transcript", "call_text",
        "input", "dialogue", "content", "通話内容",
    ]
    for key in candidates:
        if key and key in row:
            value = row[key]
            if isinstance(value, str) and value.strip():
                return value.strip()
            if isinstance(value, list):
                parts = []
                for x in value:
                    if isinstance(x, dict):
                        role = x.get("role", x.get("speaker", ""))
                        content = x.get("content", x.get("text", ""))
                        if content:
                            parts.append(f"{role}: {content}" if role else str(content))
                    elif x:
                        parts.append(str(x))
                if parts:
                    return "\n".join(parts)
    return None


def get_label_field(row: dict[str, Any], requested: str | None) -> str | None:
    candidates = [requested] if requested else []
    candidates += ["gold_label", "label", "gold", "target", "正解ラベル"]
    for key in candidates:
        if key and key in row:
            label = normalize_label(row[key])
            if label:
                return label
    return None


def knowledge_text(doc: dict[str, Any]) -> str:
    # Accommodate common knowledge-base schemas without exposing source text in logs.
    fields = [
        "text", "content", "body", "knowledge", "description",
        "summary", "内容", "本文", "概要",
    ]
    chunks = []
    for key in fields:
        value = doc.get(key)
        if isinstance(value, str) and value.strip() and value.strip() not in chunks:
            chunks.append(value.strip())
    if not chunks:
        # Some KBs store the actual text under title or document.
        for key in ("title", "document", "name"):
            value = doc.get(key)
            if isinstance(value, str) and value.strip():
                chunks.append(value.strip())
    return "\n".join(chunks).strip()


def doc_metadata(doc: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "id": str(doc.get("id", doc.get("doc_id", f"doc_{index + 1}"))),
        "category": doc.get("category", doc.get("type", "unknown")),
        "title": doc.get("title", ""),
    }


def strip_thinking(text: str) -> str:
    # Remove one or more Qwen/DeepSeek-style reasoning blocks.
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<think>.*$", " ", text, flags=re.IGNORECASE | re.DOTALL)
    return text.strip()


def parse_prediction(content: str) -> str | None:
    s = strip_thinking(content).strip().lower()
    # Prefer a standalone label; avoid matching "not fraud" as fraud.
    matches = re.findall(r"(?<![a-z])(?:fraud|normal)(?![a-z])", s)
    if not matches:
        return None
    return matches[-1]


def call_chat_api(
    api_url: str,
    transcript: str,
    retrieved: list[dict[str, Any]],
    max_tokens: int,
    timeout: int,
) -> tuple[str | None, str | None, dict[str, Any] | None]:
    if retrieved:
        knowledge = "\n\n".join(
            f"[知識{n}] {d['text']}" for n, d in enumerate(retrieved, 1)
        )
    else:
        knowledge = "該当する追加知識はありません。"

    system = (
        "あなたは電話会話の特殊詐欺リスクを分類する判定器です。"
        "会話本文を主な根拠として判定してください。"
        "追加知識は参考情報であり、会話に存在しない事実を作らないでください。"
        "警察・行政・金融機関などを名乗ることだけで詐欺と断定せず、"
        "送金、口座情報、暗証番号、電子マネー、資産移動、秘密の指示、"
        "外部連絡先への誘導など、具体的な要求や状況を確認してください。"
        "出力は必ず fraud または normal のどちらか1語だけにしてください。"
        "説明、記号、<think>タグは出力しないでください。"
    )
    user = (
        f"【通話内容】\n{transcript}\n\n"
        f"【検索された追加知識】\n{knowledge}\n\n"
        "この通話を分類してください。回答:"
    )
    payload = {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        api_url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
        data = json.loads(raw)
        content = data["choices"][0]["message"].get("content", "")
        usage = data.get("usage")
        return parse_prediction(content), content, usage
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as e:
        return None, None, {"error": f"{type(e).__name__}: {e}"}


def calculate_metrics(records: list[dict[str, Any]], key: str) -> dict[str, Any]:
    tp = fp = fn = tn = unknown = 0
    for r in records:
        gold = r["gold"]
        pred = r.get(key)
        if pred not in ("fraud", "normal"):
            unknown += 1
        elif gold == "fraud" and pred == "fraud":
            tp += 1
        elif gold == "normal" and pred == "fraud":
            fp += 1
        elif gold == "fraud" and pred == "normal":
            fn += 1
        elif gold == "normal" and pred == "normal":
            tn += 1
    total = len(records)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": accuracy, "precision_fraud": precision,
        "recall_fraud": recall, "f1_fraud": f1,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn, "unknown": unknown,
        "total": total,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Qwen3.5 ZenSagi: local Embedding RAG evaluation"
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--knowledge-base", type=Path, default=DEFAULT_KB)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--api", default=DEFAULT_API)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--text-field", default="conversation")
    parser.add_argument("--label-field", default="gold_label")
    parser.add_argument("--mode", choices=["both", "rag"], default="both")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--min-score", type=float, default=0.50,
        help="Embedding cosine similarity threshold. Tune on a separate validation set."
    )
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--offline", action="store_true",
                        help="Use only locally cached/downloaded embedding model.")
    parser.add_argument("--device", default="cpu",
                        help="Embedding device: cpu, cuda, or auto (default cpu).")
    args = parser.parse_args()

    dataset_path = args.input if args.input.is_absolute() else PROJECT_DIR / args.input
    kb_path = args.knowledge_base if args.knowledge_base.is_absolute() else PROJECT_DIR / args.knowledge_base
    output_dir = args.output_dir if args.output_dir.is_absolute() else PROJECT_DIR / args.output_dir

    if not dataset_path.is_file():
        log(f"[ERROR] 評価データがありません: {dataset_path}")
        return 2
    if not kb_path.is_file():
        log(f"[ERROR] 知識データがありません: {kb_path}")
        return 2
    if args.top_k < 1:
        log("[ERROR] --top-k は1以上にしてください。")
        return 2
    if not -1.0 <= args.min_score <= 1.0:
        log("[ERROR] --min-score は -1〜1 の範囲にしてください。")
        return 2

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        log("[ERROR] sentence-transformers がありません。")
        log("仮想環境で次を実行してください: pip install -U sentence-transformers numpy")
        return 2

    rows = load_jsonl(dataset_path)
    if args.limit > 0:
        rows = rows[:args.limit]

    samples = []
    for row in rows:
        transcript = get_text_field(row, args.text_field)
        gold = get_label_field(row, args.label_field)
        if not transcript or not gold:
            log(
                f"[ERROR] 入力文または正解ラベルを取得できない行があります。"
                f" line={row.get('_source_line')}, keys={list(row.keys())}"
            )
            return 2
        samples.append({
            "line": row.get("_source_line"),
            "id": row.get("id", row.get("_source_line")),
            "transcript": transcript,
            "gold": gold,
        })

    raw_docs = load_jsonl(kb_path)
    docs = []
    for i, doc in enumerate(raw_docs):
        text_value = knowledge_text(doc)
        if text_value:
            docs.append({**doc_metadata(doc, i), "text": text_value})
    if not docs:
        log("[ERROR] 知識データから本文を抽出できません。JSONLのキーを確認してください。")
        return 2

    log(f"評価データ: {dataset_path} ({len(samples)}件)")
    log(f"知識データ: {kb_path} ({len(docs)}文書)")
    log(f"モード: {args.mode}; API: {args.api}; thinking=False; max_tokens={args.max_tokens}")
    log(f"Embedding: {args.embedding_model}; device={args.device}; top_k={args.top_k}; min_score={args.min_score:.3f}")
    log("Embeddingモデルを読み込み中...")
    try:
        model = SentenceTransformer(
            args.embedding_model,
            device=None if args.device == "auto" else args.device,
        )
    except Exception as e:
        log(f"[ERROR] Embeddingモデルを読み込めません: {type(e).__name__}: {e}")
        if args.offline:
            log("ローカルキャッシュにモデルがない可能性があります。--offlineを外して一度実行してください。")
        return 2

    # E5 requires role prefixes: passage for corpus, query for user input.
    passage_inputs = [f"passage: {d['text']}" for d in docs]
    try:
        doc_vectors = model.encode(
            passage_inputs, convert_to_numpy=True, normalize_embeddings=True,
            batch_size=args.batch_size, show_progress_bar=False,
        )
    except Exception as e:
        log(f"[ERROR] 知識文書のEmbeddingに失敗: {type(e).__name__}: {e}")
        return 2

    log("知識ベクトルを作成しました。評価を開始します。")
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    records: list[dict[str, Any]] = []
    start_all = time.perf_counter()

    for idx, sample in enumerate(samples, 1):
        query_vector = model.encode(
            [f"query: {sample['transcript']}"],
            convert_to_numpy=True, normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        scores = np.dot(doc_vectors, query_vector)
        order = np.argsort(scores)[::-1][:args.top_k]
        retrieved = []
        for doc_index in order:
            score = float(scores[doc_index])
            if score >= args.min_score:
                d = docs[int(doc_index)]
                retrieved.append({
                    "id": d["id"],
                    "category": d["category"],
                    "title": d["title"],
                    "score": score,
                    "text": d["text"],
                })

        record: dict[str, Any] = {
            "line": sample["line"], "id": sample["id"], "gold": sample["gold"],
            "retrieved_docs": [
                {k: d[k] for k in ("id", "category", "title", "score")}
                for d in retrieved
            ],
            "retrieved_count": len(retrieved),
        }

        # no-RAG baseline
        if args.mode == "both":
            pred, raw, usage = call_chat_api(
                args.api, sample["transcript"], [], args.max_tokens, args.timeout
            )
            record["no_rag"] = {
                "prediction": pred, "raw_output": raw, "usage": usage,
            }

        # Embedding RAG
        pred, raw, usage = call_chat_api(
            args.api, sample["transcript"], retrieved, args.max_tokens, args.timeout
        )
        record["rag"] = {"prediction": pred, "raw_output": raw, "usage": usage}
        records.append(record)

        if args.mode == "both":
            nr = record["no_rag"]["prediction"]
            log(
                f"[{idx:03d}/{len(samples):03d}] gold={sample['gold']:<6} "
                f"no-RAG={str(nr):<6} RAG={str(pred):<6} "
                f"retrieved={len(retrieved)}"
            )
        else:
            log(
                f"[{idx:03d}/{len(samples):03d}] gold={sample['gold']:<6} "
                f"RAG={str(pred):<6} retrieved={len(retrieved)}"
            )

    elapsed = time.perf_counter() - start_all
    jsonl_path = output_dir / f"predictions_{timestamp}.jsonl"
    csv_path = output_dir / f"predictions_{timestamp}.csv"
    summary_path = output_dir / f"summary_{timestamp}.json"

    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    csv_fields = [
        "line", "id", "gold", "no_rag_prediction", "rag_prediction",
        "retrieved_count", "retrieved_docs",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in records:
            writer.writerow({
                "line": r["line"], "id": r["id"], "gold": r["gold"],
                "no_rag_prediction": r.get("no_rag", {}).get("prediction", ""),
                "rag_prediction": r["rag"]["prediction"] or "",
                "retrieved_count": r["retrieved_count"],
                "retrieved_docs": json.dumps(r["retrieved_docs"], ensure_ascii=False),
            })

    rag_metrics = calculate_metrics(records, "rag_prediction") if False else None
    # Metrics helper reads a flat prediction key; create temporary flat records.
    rag_flat = [{"gold": r["gold"], "rag_prediction": r["rag"]["prediction"]} for r in records]
    rag_metrics = calculate_metrics(rag_flat, "rag_prediction")
    summary: dict[str, Any] = {
        "dataset": str(dataset_path), "knowledge_base": str(kb_path),
        "embedding_model": args.embedding_model, "device": args.device,
        "mode": args.mode, "top_k": args.top_k, "min_score": args.min_score,
        "documents": len(docs), "evaluated": len(records),
        "rag": rag_metrics, "elapsed_seconds": elapsed,
        "seconds_per_sample": elapsed / len(records) if records else 0,
    }
    if args.mode == "both":
        nr_flat = [{"gold": r["gold"], "no_rag_prediction": r["no_rag"]["prediction"]} for r in records]
        summary["no_rag"] = calculate_metrics(nr_flat, "no_rag_prediction")
        summary["rag_minus_no_rag"] = {
            k: summary["rag"][k] - summary["no_rag"][k]
            for k in ("accuracy", "precision_fraud", "recall_fraud", "f1_fraud")
        }
    summary["rag_coverage"] = sum(r["retrieved_count"] > 0 for r in records)
    summary["rag_coverage_rate"] = summary["rag_coverage"] / len(records) if records else 0
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    log("\n===== 評価結果 =====")
    if args.mode == "both":
        for label, metrics in (("no_rag", summary["no_rag"]), ("rag", summary["rag"])):
            log(
                f"[{label}] Accuracy={metrics['accuracy']:.4f} "
                f"Precision={metrics['precision_fraud']:.4f} "
                f"Recall={metrics['recall_fraud']:.4f} F1={metrics['f1_fraud']:.4f}"
            )
            log(
                f" TP={metrics['TP']} FP={metrics['FP']} FN={metrics['FN']} "
                f"TN={metrics['TN']} unknown={metrics['unknown']}"
            )
        log(f"RAG - no-RAG: {summary['rag_minus_no_rag']}")
    else:
        m = summary["rag"]
        log(
            f"[rag] Accuracy={m['accuracy']:.4f} Precision={m['precision_fraud']:.4f} "
            f"Recall={m['recall_fraud']:.4f} F1={m['f1_fraud']:.4f}"
        )
        log(f" TP={m['TP']} FP={m['FP']} FN={m['FN']} TN={m['TN']} unknown={m['unknown']}")
    log(f"RAG適用率: {summary['rag_coverage']}/{len(records)} ({summary['rag_coverage_rate']:.1%})")
    log(f"経過時間: {elapsed:.1f}秒 ({elapsed / len(records):.2f}秒/件)")
    log(f"詳細JSONL: {jsonl_path}")
    log(f"詳細CSV: {csv_path}")
    log(f"集計JSON: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
