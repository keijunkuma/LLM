#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""特殊詐欺判定モデルの評価スクリプト集（旧 evaluate_*.py を統合）。

    usage: python evaluate.py <command> [options]

    commands:
      openai-api        OpenAI互換API(LM Studio/vLLM)で二択評価 (旧 evaluate_fraud_calls.py)
      hf-local          Transformers+PEFTでローカル評価 (旧 evaluate_local.py)
      q6k-http          llama.cpp /completion APIで評価 (旧 evaluate_q6k_http.py)
      q6k-chat          llama.cpp Chat Completions APIで評価 (旧 evaluate_q6k_chat_http.py)
      qwen35-gguf       llama-cpp-pythonでBase/Instruct/LoRAのGGUFを比較 (旧 evaluate_qwen35_gguf.py)
      instruct-vs-lora  Instruct vs Base+LoRA の72件比較 (旧 evaluate_qwen35_instruct_vs_trained_lora_fixed.py)

    各コマンドのオプション: python evaluate.py <command> --help

hf-local は torch / transformers / peft / pandas / scikit-learn を、
qwen35-gguf と instruct-vs-lora は llama-cpp-python を、そのコマンド実行時にだけ読み込む。
"""
from __future__ import annotations

import argparse
import base64
import csv
import gc
import json
import math
import os
import re
import statistics
import sys
import time
import zlib
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError

from fraud_eval import (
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


# ============================================================================
# openai-api: OpenAI互換APIで二択評価（旧 evaluate_fraud_calls.py）
# ============================================================================
# 二択（fraud / normal）で特殊詐欺検知LLMを評価するスクリプト。
#
# 入力: JSONL（1行につき1会話）
# 出力: 会話ごとのCSV、評価指標JSON
# 接続: LM Studio / vLLM などのOpenAI互換API

VALID_LABELS = {"fraud", "normal"}
LABEL_ALIASES = {
    "fraud": "fraud", "scam": "fraud", "詐欺": "fraud", "特殊詐欺": "fraud",
    "normal": "normal", "legitimate": "normal", "non_fraud": "normal",
    "not fraud": "normal", "非詐欺": "normal", "詐欺ではない": "normal", "正常": "normal",
}

FRAUD_CALLS_SYSTEM_PROMPT = """あなたは、電話会話が特殊詐欺に該当するかを判定する防犯支援システムです。
入力された会話文だけを根拠に、必ず次の二択で判定してください。
- fraud: 特殊詐欺に該当する、または詐欺の疑いがある
- normal: 特殊詐欺に該当しない

会話が途中で終わっていても、保留・不明とは回答せず、その時点で確認できる発言内容から fraud / normal のどちらかを選んでください。
単語が一つ含まれるだけで詐欺と決めつけず、会話全体の文脈を見てください。
入力にない情報やニュース記事の内容を推測で補わないでください。
必ず次のJSONだけを出力してください。前置きやMarkdownは不要です。
{"label":"fraud または normal","confidence":0から100の整数,"reason":"判断理由を日本語で簡潔に"}"""


def fraud_calls_normalize_label(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    # JSONラベルは基本的に完全一致。日本語の簡易出力にも対応。
    if text in LABEL_ALIASES:
        return LABEL_ALIASES[text]
    # 文中の肯定・否定を誤認しないよう、正常表現を先に確認。
    if re.search(r"詐欺ではない|詐欺に該当しない|非詐欺|正常|not\s+fraud|non[- ]?fraud|legitimate", text):
        return "normal"
    if re.search(r"特殊詐欺|詐欺|\bfraud\b|\bscam\b", text):
        return "fraud"
    return None


def render_conversation(value: Any) -> str:
    """conversationの文字列、または[{speaker,text}, ...]を整形する。"""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        lines: list[str] = []
        for turn in value:
            if not isinstance(turn, dict):
                continue
            speaker = str(turn.get("speaker", "話者")).strip()
            text = str(turn.get("text", "")).strip()
            if text:
                lines.append(f"{speaker}: {text}")
        return "\n".join(lines)
    return ""


def parse_model_output(raw: str, threshold: int = 70) -> tuple[str | None, int | None, str, str | None]:
    """JSONを優先。旧形式「割合: 85%」にも対応。解析不能時は形式エラーとする。"""
    raw = (raw or "").strip()
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", raw):
        try:
            obj, _ = decoder.raw_decode(raw[match.start():])
            if isinstance(obj, dict):
                label = fraud_calls_normalize_label(obj.get("label"))
                if label:
                    confidence = obj.get("confidence")
                    try:
                        confidence = int(float(str(confidence).replace("%", "")))
                        confidence = max(0, min(100, confidence))
                    except (TypeError, ValueError):
                        confidence = None
                    reason = str(obj.get("reason", "")).strip()
                    return label, confidence, reason, None
        except json.JSONDecodeError:
            continue

    # 旧出力形式を利用する場合、割合は「詐欺である可能性」として扱う。
    ratio = re.search(r"(?:詐欺(?:の)?(?:可能性|確率)|割合|confidence)\s*[:：=]?\s*(\d{1,3})\s*%", raw, re.IGNORECASE)
    if ratio:
        confidence = max(0, min(100, int(ratio.group(1))))
        label = "fraud" if confidence >= threshold else "normal"
        reason_match = re.search(r"理由\s*[:：]\s*(.*)", raw, re.IGNORECASE | re.DOTALL)
        reason = reason_match.group(1).strip()[:1000] if reason_match else raw[:1000]
        return label, confidence, reason, f"割合形式を解析。しきい値={threshold}%"

    # JSON以外の短い出力にも対応。否定を肯定より先に調べる。
    if re.search(r"詐欺ではない|詐欺に該当しない|非詐欺|正常|\bnormal\b|not\s+fraud", raw, re.IGNORECASE):
        return "normal", None, raw[:1000], "JSON形式ではないため本文から二択判定を抽出"
    if re.search(r"特殊詐欺|詐欺|\bfraud\b|\bscam\b", raw, re.IGNORECASE):
        return "fraud", None, raw[:1000], "JSON形式ではないため本文から二択判定を抽出"
    return None, None, raw[:1000], "出力からfraud / normalを読み取れませんでした"


def fraud_calls_load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{line_no}行目がJSONとして不正です: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"{line_no}行目はJSONオブジェクトにしてください")
            item_id = str(item.get("id", f"line_{line_no}"))
            if item_id in seen_ids:
                raise ValueError(f"idが重複しています: {item_id}")
            seen_ids.add(item_id)
            gold = fraud_calls_normalize_label(item.get("gold_label"))
            if gold not in VALID_LABELS:
                raise ValueError(f"{line_no}行目 ({item_id}) の gold_label は fraud / normal のいずれかにしてください")
            conversation = render_conversation(item.get("conversation"))
            if not conversation:
                raise ValueError(f"{line_no}行目 ({item_id}) の conversation が空です")
            status = str(item.get("conversation_status", "complete")).strip().lower()
            if status not in {"complete", "partial"}:
                raise ValueError(f"{line_no}行目 ({item_id}) の conversation_status は complete / partial にしてください")
            item.update({"id": item_id, "gold_label": gold, "conversation_text": conversation,
                         "conversation_status": status})
            rows.append(item)
    if not rows:
        raise ValueError("入力ファイルに評価対象の会話がありません")
    labels = {row["gold_label"] for row in rows}
    if labels != VALID_LABELS:
        missing = ", ".join(sorted(VALID_LABELS - labels))
        print(f"注意: 評価データに片方のクラスがありません（不足: {missing}）。全指標を計算できない場合があります。", file=sys.stderr)
    return rows


def safe_rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def percentile_95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return round(ordered[index], 4)


def fraud_calls_calculate_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in results if r.get("api_error") is None and r.get("format_error") is None
             and r.get("predicted_label") in VALID_LABELS]
    tp = sum(r["gold_label"] == "fraud" and r["predicted_label"] == "fraud" for r in valid)
    fn = sum(r["gold_label"] == "fraud" and r["predicted_label"] == "normal" for r in valid)
    fp = sum(r["gold_label"] == "normal" and r["predicted_label"] == "fraud" for r in valid)
    tn = sum(r["gold_label"] == "normal" and r["predicted_label"] == "normal" for r in valid)
    precision = safe_rate(tp, tp + fp)
    recall = safe_rate(tp, tp + fn)
    f1 = (round(2 * precision * recall / (precision + recall), 4)
          if precision is not None and recall is not None and precision + recall else None)
    latencies = [r["elapsed_seconds"] for r in results if r.get("api_error") is None
                 and r.get("elapsed_seconds") is not None]
    partial_valid = [r for r in valid if r.get("conversation_status") == "partial"]
    partial_correct = sum(r["gold_label"] == r["predicted_label"] for r in partial_valid)
    return {
        "input_conversation_count": len(results),
        "valid_prediction_count": len(valid),
        "prediction_coverage": safe_rate(len(valid), len(results)),
        "accuracy": safe_rate(tp + tn, len(valid)),
        "confusion_matrix": {"true_positive": tp, "false_positive": fp,
                              "true_negative": tn, "false_negative": fn},
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate_fpr": safe_rate(fp, fp + tn),
        "false_negative_rate_fnr": safe_rate(fn, fn + tp),
        "partial_conversation_count": sum(r.get("conversation_status") == "partial" for r in results),
        "partial_valid_prediction_accuracy": safe_rate(partial_correct, len(partial_valid)),
        "format_error_count": sum(r.get("format_error") is not None for r in results),
        "api_error_count": sum(r.get("api_error") is not None for r in results),
        "inference_time_seconds_mean": round(sum(latencies) / len(latencies), 4) if latencies else None,
        "inference_time_seconds_p95": percentile_95(latencies),
        "inference_time_sample_count": len(latencies),
        "metric_note": "詐欺(fraud)を陽性クラスとして二値評価。complete / partialの両方を評価に含む。APIエラー・形式エラーは分類指標から除外し、件数と予測カバー率を別途報告。",
    }


def fraud_calls_main() -> int:
    parser = argparse.ArgumentParser(description="特殊詐欺会話LLMの二値評価（詐欺 / 正常）")
    parser.add_argument("--input", default="evaluation.jsonl", help="評価データJSONL")
    parser.add_argument("--output", default="evaluation_results.csv", help="各会話の結果CSV")
    parser.add_argument("--summary", default="evaluation_summary.json", help="集計指標JSON")
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "http://localhost:1234/v1"), help="OpenAI互換API URL")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "local-model"), help="APIに指定するモデル名")
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", "not-needed"), help="APIキー（ローカルAPIでは通常不要）")
    parser.add_argument("--max-tokens", type=int, default=256, help="1会話あたりの最大生成トークン数")
    parser.add_argument("--threshold", type=int, default=70, help="旧形式『割合: xx%』のfraud判定しきい値")
    parser.add_argument("--timeout", type=float, default=180.0, help="APIタイムアウト秒")
    parser.add_argument("--limit", type=int, default=0, help="動作確認用の最大件数。0なら全件")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 100:
        parser.error("--threshold は0～100で指定してください")

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"入力ファイルが見つかりません: {input_path}", file=sys.stderr)
        return 2
    try:
        data = fraud_calls_load_jsonl(input_path)
    except ValueError as exc:
        print(f"入力データエラー: {exc}", file=sys.stderr)
        return 2
    if args.limit > 0:
        data = data[:args.limit]

    try:
        from openai import OpenAI
    except ImportError:
        print("openaiライブラリがありません。python -m pip install -r requirements.txt を実行してください。", file=sys.stderr)
        return 2

    client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=args.timeout)
    results: list[dict[str, Any]] = []
    print(f"評価開始: {len(data)}件 / model={args.model} / endpoint={args.base_url}")

    for index, item in enumerate(data, start=1):
        started = time.perf_counter()
        result: dict[str, Any] = {
            "id": item["id"], "source_id": item.get("source_id", ""),
            "source_title": item.get("source_title", ""), "source_url": item.get("source_url", ""),
            "dialogue_origin": item.get("dialogue_origin", ""),
            "scenario_type": item.get("scenario_type", ""),
            "conversation_status": item["conversation_status"],
            "gold_label": item["gold_label"], "predicted_label": "",
            "confidence": None, "reason": "", "raw_output": "",
            "elapsed_seconds": None, "parse_note": "", "format_error": None, "api_error": None,
        }
        try:
            # ニュース情報・キーワード・正解ラベルは渡さず、会話文だけを入力する。
            response = client.chat.completions.create(
                model=args.model,
                messages=[
                    {"role": "system", "content": FRAUD_CALLS_SYSTEM_PROMPT},
                    {"role": "user", "content": "次の電話会話を詐欺か正常かの二択で判定してください。\n\n" + item["conversation_text"]},
                ],
                temperature=0,
                max_tokens=args.max_tokens,
            )
            raw = response.choices[0].message.content or ""
            label, confidence, reason, parse_note = parse_model_output(raw, threshold=args.threshold)
            result.update({"predicted_label": label or "", "confidence": confidence,
                           "reason": reason, "raw_output": raw, "parse_note": parse_note or ""})
            if label is None:
                result["format_error"] = "モデル出力から二択ラベルを解析できませんでした"
        except Exception as exc:  # 1件の失敗で全評価を止めない
            result["api_error"] = f"{type(exc).__name__}: {exc}"
        finally:
            result["elapsed_seconds"] = round(time.perf_counter() - started, 4)
        results.append(result)
        pred_display = result["predicted_label"] or "形式エラー"
        print(f"[{index}/{len(data)}] {item['id']}: gold={result['gold_label']} / pred={pred_display} / {result['elapsed_seconds']}s")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "source_id", "source_title", "source_url", "dialogue_origin", "scenario_type",
              "conversation_status", "gold_label", "predicted_label", "confidence", "reason",
              "elapsed_seconds", "parse_note", "format_error", "api_error", "raw_output"]
    with output_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    summary = fraud_calls_calculate_metrics(results)
    summary.update({"model": args.model, "base_url": args.base_url,
                    "legacy_ratio_threshold_percent": args.threshold,
                    "input_file": str(input_path), "result_file": str(output_path)})
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 二値評価結果（fraud / normal） ===")
    for key in ["input_conversation_count", "valid_prediction_count", "prediction_coverage", "accuracy",
                "precision", "recall", "f1", "false_positive_rate_fpr", "false_negative_rate_fnr",
                "partial_conversation_count", "partial_valid_prediction_accuracy", "format_error_count",
                "api_error_count", "inference_time_seconds_mean", "inference_time_seconds_p95"]:
        print(f"{key}: {summary.get(key)}")
    print(f"\n結果CSV: {output_path.resolve()}\n集計JSON: {summary_path.resolve()}")
    return 0


# ============================================================================
# hf-local: Transformers+PEFTでローカル評価（旧 evaluate_local.py）
# ============================================================================

LOCAL_SYSTEM_PROMPT = """あなたは電話会話の特殊詐欺判定モデルです。
会話の発言内容と文脈を根拠に、必ず二択で判定してください。

labelは fraud または normal のどちらかにしてください。
reasonには日本語で判定理由を記述してください。
evidenceには判断根拠となる会話中の発言を原文どおり記載してください。

JSONオブジェクトのみを出力してください。
出力形式：
{
  "label": "fraud または normal",
  "reason": "判定理由",
  "evidence": ["根拠となる発言"]
}
"""


def load_dataset(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def conversation_to_text(conversation):
    if isinstance(conversation, str):
        return conversation

    lines = []
    for item in conversation:
        if isinstance(item, dict):
            speaker = item.get("speaker", "不明")
            content = item.get("text", "")
            lines.append(f"{speaker}: {content}")
        else:
            lines.append(str(item))

    return "\n".join(lines)


def make_prompt(tokenizer, conversation):
    user_text = (
        "以下の電話会話を特殊詐欺か正常か判定してください。\n\n"
        + conversation
    )

    messages = [
        {"role": "system", "content": LOCAL_SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]

    # モデルに登録されたChat Templateがある場合は使用
    if tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

    # Chat TemplateがないBaseモデル用のフォールバック
    return (
        f"{LOCAL_SYSTEM_PROMPT}\n\n"
        f"会話:\n{user_text}\n\n"
        "回答:\n"
    )


def extract_json(text):
    # Markdownのコードフェンスを除去
    text = re.sub(r"```(?:json)?", "", text)
    text = text.replace("```", "").strip()

    # JSON部分を抽出
    start = text.find("{")
    end = text.rfind("}")

    if start < 0 or end <= start:
        return None

    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def local_load_model(model_path, adapter_path=None):
    print(f"モデル読み込み: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True
    )

    if adapter_path:
        print(f"LoRA読み込み: {adapter_path}")
        model = PeftModel.from_pretrained(
            model,
            adapter_path
        )

    model.eval()
    return model, tokenizer


def predict(model, tokenizer, conversation, max_new_tokens):
    prompt = make_prompt(tokenizer, conversation)

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    start = time.perf_counter()

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id,
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    # 入力部分を除き、生成部分だけを取り出す
    generated = output[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(
        generated,
        skip_special_tokens=True
    ).strip()

    return answer, elapsed


def evaluate(args):
    model, tokenizer = local_load_model(
        args.model,
        args.adapter
    )

    data = load_dataset(args.input)

    if args.limit:
        data = data[:args.limit]

    results = []

    # 最初の1件はウォームアップとして実行
    if data:
        warmup_conversation = conversation_to_text(
            data[0]["conversation"]
        )
        predict(
            model,
            tokenizer,
            warmup_conversation,
            args.max_new_tokens
        )

    for i, item in enumerate(data, 1):
        conversation = conversation_to_text(
            item["conversation"]
        )

        raw, elapsed = predict(
            model,
            tokenizer,
            conversation,
            args.max_new_tokens
        )

        parsed = extract_json(raw)

        if parsed:
            label = str(parsed.get("label", "")).lower().strip()
            if label not in ("fraud", "normal"):
                label = "invalid"
            reason = parsed.get("reason", "")
            evidence = parsed.get("evidence", [])
        else:
            label = "invalid"
            reason = ""
            evidence = []

        if isinstance(evidence, str):
            evidence = [evidence]

        evidence_match = (
            bool(evidence)
            and all(
                str(e).strip() in conversation
                for e in evidence
            )
        )

        results.append({
            "id": item.get("id", str(i)),
            "gold_label": item["gold_label"],
            "predicted_label": label,
            "correct": label == item["gold_label"],
            "reason": reason,
            "evidence": json.dumps(
                evidence, ensure_ascii=False
            ),
            "evidence_match": evidence_match,
            "valid_json": parsed is not None,
            "inference_seconds": elapsed,
            "raw_output": raw,
        })

        print(
            f"[{i}/{len(data)}] "
            f"正解={item['gold_label']} "
            f"予測={label} "
            f"時間={elapsed:.2f}s"
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(results)
    df.to_csv(
        output_dir / "predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    with open(
        output_dir / "predictions.jsonl",
        "w",
        encoding="utf-8"
    ) as f:
        for row in results:
            f.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )

    valid = df[
        df["predicted_label"].isin(["fraud", "normal"])
    ]

    if len(valid):
        y_true = valid["gold_label"]
        y_pred = valid["predicted_label"]

        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(
            y_true, y_pred,
            pos_label="fraud",
            zero_division=0
        )
        recall = recall_score(
            y_true, y_pred,
            pos_label="fraud",
            zero_division=0
        )
        f1 = f1_score(
            y_true, y_pred,
            pos_label="fraud",
            zero_division=0
        )

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=["normal", "fraud"]
        ).ravel()

        fpr = fp / (fp + tn) if fp + tn else 0
        fnr = fn / (fn + tp) if fn + tp else 0
    else:
        accuracy = precision = recall = f1 = 0
        fpr = fnr = 0
        tn = fp = fn = tp = 0

    summary = {
        "total": len(df),
        "valid_predictions": len(valid),
        "valid_prediction_rate": len(valid) / len(df)
            if len(df) else 0,
        "strict_accuracy_all_cases": (
            int(df["correct"].sum()) / len(df)
            if len(df) else 0
        ),
        "accuracy_valid_only": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "fnr": fnr,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "json_valid_rate": (
            float(df["valid_json"].mean())
            if len(df) else 0
        ),
        "evidence_exact_match_rate": (
            float(df["evidence_match"].mean())
            if len(df) else 0
        ),
        "average_inference_seconds": (
            float(df["inference_seconds"].mean())
            if len(df) else 0
        ),
        "p95_inference_seconds": (
            float(df["inference_seconds"].quantile(0.95))
            if len(df) else 0
        ),
    }

    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            summary,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n===== 評価結果 =====")
    print(json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    ))


def _local_import_deps() -> None:
    """重い依存関係は hf-local 実行時にだけ読み込む。"""
    global pd, torch, AutoTokenizer, AutoModelForCausalLM, PeftModel
    global accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    import pandas as pd
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix,
    )


def local_main() -> int:
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0)

    args = parser.parse_args()
    _local_import_deps()
    evaluate(args)
    return 0


# ============================================================================
# q6k-http: llama.cpp /completion APIで評価（旧 evaluate_q6k_http.py）
# ============================================================================
# Evaluate a llama.cpp /completion model on a JSONL binary call dataset.
#
# Default input: test_mixed_eval.jsonl
# Default endpoint: http://127.0.0.1:18082/completion
#
# Recognizes common JSONL schemas, including {"text": ..., "label": ...}
# and chat-style {"messages": [{"role": "user", "content": ...}], "label": ...}.
# For unusual schemas, pass --text-field and/or --label-field.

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


def q6k_parse_prediction(content: str) -> str | None:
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


def q6k_evaluate_one(args: argparse.Namespace, line_no: int, call_text: str, gold: str) -> dict[str, Any]:
    content, raw = call_model(args.url, PROMPT_TEMPLATE.format(call_text=call_text), args.n_predict, args.timeout)
    prediction = q6k_parse_prediction(content)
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


def q6k_main() -> int:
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
            row = q6k_evaluate_one(args, line_no, call_text, gold)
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


# ============================================================================
# q6k-chat: llama.cpp Chat Completions APIで評価（旧 evaluate_q6k_chat_http.py）
# ============================================================================
# Evaluate a llama.cpp Qwen model through Chat Completions with thinking disabled.
#
# Default dataset: /home/tokusagi/tokushusagi/test_mixed_eval.jsonl
# Default endpoint: http://127.0.0.1:18082/v1/chat/completions
#
# The script keeps call transcripts out of logs and result files by default.
# It stores model responses, labels, token usage, finish reasons, and metrics.

SYSTEM_TEXT = (
    "あなたは日本語の通話内容を二値分類する判定器です。"
    "通話本文に実際に書かれている情報だけを根拠に判定してください。"
    "特殊詐欺の疑いがある場合は fraud、疑いがない場合は normal と判断します。"
    "通話本文に存在しない事実を補ってはいけません。"
    "回答は fraud または normal の1語だけにしてください。"
    "説明、理由、思考過程、タグ、Markdownは出力しないでください。"
)


def q6k_chat_parse_prediction(content: str) -> str | None:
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


def q6k_chat_evaluate_one(args: argparse.Namespace, line_no: int, call_text: str, gold: str) -> dict[str, Any]:
    content, metadata = call_chat_api(
        args.url, args.model, SYSTEM_TEXT, call_text, args.max_tokens, args.timeout,
    )
    prediction = q6k_chat_parse_prediction(content)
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


def q6k_chat_main() -> int:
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
            row = q6k_chat_evaluate_one(args, line_no, call_text, gold)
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


# ============================================================================
# qwen35-gguf: llama-cpp-pythonでGGUFを比較（旧 evaluate_qwen35_gguf.py）
# ============================================================================
# Qwen3.5 GGUF / GGUF-LoRA special-fraud evaluation.
#
# Uses llama-cpp-python directly. No Transformers, sklearn, HTTP server, or API.
# Input: JSONL, one record per line. Expected fields include gold_label and
# conversation (string or list of {speaker/text} or {role/content}).

PROJECT = Path('/home/tokusagi/tokushusagi')
DEFAULT_INPUT = PROJECT / 'test_mixed_eval.jsonl'
DEFAULT_BASE = PROJECT / 'model/Qwen3.5-4B-Base.Q4_K_M.gguf'
DEFAULT_INSTRUCT = PROJECT / 'model/Qwen3.5-4B-Instruct-Q4_K_M.gguf'

GGUF_SYSTEM_PROMPT = '''あなたは電話会話を分類する評価用AIです。
会話内容だけを根拠に、特殊詐欺に該当するかを判定してください。

判定基準:
- fraud: なりすまし、架空請求、還付金詐欺、投資詐欺、口座・暗証番号・認証コード等をだまし取ろうとする行為など、特殊詐欺または詐欺の疑いが明確にある会話。
- normal: 日常会話、正当な連絡、通常の営業・案内など、特殊詐欺と判断する根拠がない会話。

注意:
- 年齢や属性だけで詐欺と判断しないでください。
- 会話にない情報を推測しないでください。
- fraud または normal のどちらか一方を必ず選んでください。
- JSON以外の文章、Markdown、コードフェンスは出力しないでください。

出力形式:
{"label":"fraud または normal","fraud_probability":0から100の整数,"reason":"判定理由を簡潔な日本語で記述"}'''


def gguf_log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def gguf_normalize_label(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip().lower().replace(' ', '').replace('-', '_')
    if s in {'fraud', 'scam', '詐欺', '特殊詐欺', 'true', '1'}:
        return 'fraud'
    if s in {'normal', 'non_fraud', 'nonfraud', 'legitimate', 'benign', '通常', '正常', '非詐欺', '詐欺ではない', 'false', '0'}:
        return 'normal'
    # Negation must be checked before the generic word 詐欺.
    if any(x in s for x in ('非詐欺', '詐欺ではない', '詐欺ではありません', '詐欺ではなく', 'non_fraud', 'nonfraud')):
        return 'normal'
    if any(x in s for x in ('特殊詐欺', '詐欺', 'fraud', 'scam')):
        return 'fraud'
    if any(x in s for x in ('通常', '正常', '安全', '問題なし', 'normal', 'legitimate', 'benign')):
        return 'normal'
    return None


def conversation_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        lines = []
        for item in value:
            if isinstance(item, str):
                if item.strip():
                    lines.append(item.strip())
            elif isinstance(item, dict):
                who = item.get('speaker') or item.get('role') or item.get('name') or '話者'
                body = item.get('text') or item.get('content') or item.get('message') or item.get('utterance') or ''
                if body:
                    lines.append(f'{who}: {str(body).strip()}')
        return '\n'.join(lines).strip()
    if isinstance(value, dict):
        for key in ('text', 'content', 'transcript', 'dialogue', 'messages'):
            if key in value:
                return conversation_text(value[key])
    return ''


def gguf_load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f'評価データがありません: {path}')
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8-sig') as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{line_no}行目がJSONとして読めません: {exc}') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{line_no}行目がJSONオブジェクトではありません。')
            gold = None
            for key in ('gold_label', 'label', 'target', 'expected_label', 'answer', 'class'):
                if key in row:
                    gold = gguf_normalize_label(row[key])
                    if gold:
                        break
            if gold is None:
                raise ValueError(f'{line_no}行目に判定可能な正解ラベルがありません。')
            conv = ''
            for key in ('conversation', 'transcript', 'dialogue', 'call_text', 'messages', 'text'):
                if key in row:
                    conv = conversation_text(row[key])
                    if conv:
                        break
            if not conv:
                raise ValueError(f'{line_no}行目から会話本文を取得できません。conversation等のフィールドを確認してください。')
            rows.append({
                'id': str(row.get('id', row.get('case_id', line_no))),
                'gold_label': gold,
                'conversation': conv,
                'source_line': line_no,
            })
    if not rows:
        raise ValueError('評価データが0件です。')
    return rows


def extract_result(text: str) -> tuple[str | None, int | None, str]:
    """Return label, probability, reason. Tolerates JSON with surrounding text."""
    text = (text or '').strip()
    candidates = re.findall(r'\{.*?\}', text, flags=re.DOTALL)
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            label = None
            for k in ('label', 'classification', 'verdict', 'result', '判定', '分類'):
                if k in obj:
                    label = gguf_normalize_label(obj[k])
                    if label:
                        break
            prob = obj.get('fraud_probability', obj.get('probability', obj.get('詐欺確率')))
            try:
                prob = max(0, min(100, int(float(prob)))) if prob is not None else None
            except (TypeError, ValueError):
                prob = None
            reason = str(obj.get('reason', obj.get('理由', obj.get('explanation', ''))))
            if label:
                return label, prob, reason
    # Fallback: explicit label field in non-JSON output.
    m = re.search(r'(?:label|classification|verdict|判定|分類)\s*["\']?\s*[:：=]\s*["\']?\s*(fraud|normal|詐欺|通常|非詐欺)', text, re.I)
    if m:
        return gguf_normalize_label(m.group(1)), None, text[:1000]
    return gguf_normalize_label(text), None, text[:1000]


def percentile95(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    # Nearest-rank P95.
    return s[max(0, math.ceil(0.95 * len(s)) - 1)]


def gguf_safe_div(a: int, b: int) -> float | None:
    return a / b if b else None


def gguf_calculate_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in records if r['pred_label'] in ('fraud', 'normal')]
    tp = sum(r['gold_label'] == 'fraud' and r['pred_label'] == 'fraud' for r in valid)
    fp = sum(r['gold_label'] == 'normal' and r['pred_label'] == 'fraud' for r in valid)
    tn = sum(r['gold_label'] == 'normal' and r['pred_label'] == 'normal' for r in valid)
    fn = sum(r['gold_label'] == 'fraud' and r['pred_label'] == 'normal' for r in valid)
    precision = gguf_safe_div(tp, tp + fp)
    recall = gguf_safe_div(tp, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if precision is not None and recall is not None and precision + recall else 0.0
    total = len(records)
    correct = sum(r['gold_label'] == r['pred_label'] for r in records)
    latencies = [float(r['latency_seconds']) for r in records if r.get('latency_seconds') is not None]
    return {
        'total': total,
        'valid_predictions': len(valid),
        'invalid_predictions': total - len(valid),
        'valid_rate': gguf_safe_div(len(valid), total),
        'strict_accuracy': gguf_safe_div(correct, total),
        'valid_accuracy': gguf_safe_div(tp + tn, len(valid)),
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'fpr': gguf_safe_div(fp, fp + tn),
        'fnr': gguf_safe_div(fn, fn + tp),
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
        'latency_mean_seconds': statistics.mean(latencies) if latencies else None,
        'latency_p95_seconds': percentile95(latencies),
    }


def run_model(name: str, model_path: Path, lora_path: Path | None, rows: list[dict[str, Any]], args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not model_path.is_file():
        raise FileNotFoundError(f'{name}: モデルがありません: {model_path}')
    if lora_path is not None and not lora_path.is_file():
        raise FileNotFoundError(f'{name}: LoRAがありません: {lora_path}')

    try:
        from llama_cpp import Llama
    except ImportError as exc:
        raise RuntimeError('llama-cpp-python がこのPython環境にありません。現在のvenvで import llama_cpp を確認してください。') from exc

    kwargs: dict[str, Any] = {
        'model_path': str(model_path),
        'n_ctx': args.n_ctx,
        'n_gpu_layers': args.n_gpu_layers,
        'n_batch': args.n_batch,
        'n_threads': args.threads,
        'verbose': args.verbose,
    }
    if lora_path is not None:
        kwargs['lora_path'] = str(lora_path)
        kwargs['lora_scale'] = args.lora_scale

    gguf_log(f'{name}: モデル読み込み開始 ({model_path.name})' + (f' + {lora_path.name}' if lora_path else ''))
    llm = Llama(**kwargs)
    records: list[dict[str, Any]] = []
    try:
        for i, item in enumerate(rows, 1):
            user_prompt = '次の電話会話を分類してください。\n\n【電話会話】\n' + item['conversation']
            start = time.perf_counter()
            raw = ''
            pred = None
            prob = None
            reason = ''
            error = ''
            try:
                # GGUF内のchat_templateをllama.cppが利用する。
                response = llm.create_chat_completion(
                    messages=[
                        {'role': 'system', 'content': GGUF_SYSTEM_PROMPT},
                        {'role': 'user', 'content': user_prompt},
                    ],
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_tokens=args.max_tokens,
                    repeat_penalty=args.repeat_penalty,
                )
                message = response['choices'][0]['message']
                raw = message.get('content') or message.get('reasoning_content') or ''
                pred, prob, reason = extract_result(raw)
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
            elapsed = time.perf_counter() - start
            records.append({
                'condition': name,
                'id': item['id'],
                'source_line': item['source_line'],
                'gold_label': item['gold_label'],
                'pred_label': pred or 'invalid',
                'correct': bool(pred and pred == item['gold_label']),
                'fraud_probability': prob,
                'reason': reason,
                'latency_seconds': round(elapsed, 4),
                'raw_response': raw,
                'error': error,
            })
            status = 'OK' if pred else ('ERROR' if error else 'INVALID')
            gguf_log(f'{name}: {i}/{len(rows)} {item["id"]} -> {pred or "判定不能"} ({elapsed:.2f}s, {status})')
    finally:
        try:
            llm.close()
        except Exception:
            pass
        del llm
        gc.collect()

    return records, gguf_calculate_metrics(records)


def gguf_pct(value: Any) -> str:
    return '—' if value is None else f'{value * 100:.2f}%'

def seconds(value: Any) -> str:
    return '—' if value is None else f'{value:.3f}'


def write_outputs(out_dir: Path, all_results: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]], input_path: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        'input_file': str(input_path),
        'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'note': 'invalid output is excluded from valid-class confusion metrics; strict_accuracy counts invalid as incorrect.',
        'models': {},
    }
    md = [
        '# Qwen3.5 特殊詐欺検知 評価結果',
        '',
        f'- 入力: `{input_path}`',
        '- 無効出力はPrecision/Recall等の有効予測ベース集計から除外し、strict accuracyでは不正解として扱います。',
        '',
        '| 条件 | 件数 | 有効率 | Strict Accuracy | Precision | Recall | F1 | FPR | FNR | 平均秒 | P95秒 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    combined: list[dict[str, Any]] = []
    for name, (records, metrics) in all_results.items():
        summary['models'][name] = metrics
        combined.extend(records)
        md.append(
            f"| {name} | {metrics['total']} | {gguf_pct(metrics['valid_rate'])} | {gguf_pct(metrics['strict_accuracy'])} | "
            f"{gguf_pct(metrics['precision'])} | {gguf_pct(metrics['recall'])} | {gguf_pct(metrics['f1'])} | "
            f"{gguf_pct(metrics['fpr'])} | {gguf_pct(metrics['fnr'])} | "
            f"{seconds(metrics['latency_mean_seconds'])} | "
            f"{seconds(metrics['latency_p95_seconds'])} |"
        )
        model_dir = out_dir / name
        model_dir.mkdir(parents=True, exist_ok=True)
        with (model_dir / 'predictions.jsonl').open('w', encoding='utf-8') as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        if records:
            with (model_dir / 'predictions.csv').open('w', newline='', encoding='utf-8-sig') as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
                writer.writeheader()
                writer.writerows(records)
        (model_dir / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    (out_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    (out_dir / 'summary.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    if combined:
        with (out_dir / 'all_predictions.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(combined[0].keys()))
            writer.writeheader()
            writer.writerows(combined)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Qwen3.5 GGUF / LoRA 特殊詐欺検知評価')
    p.add_argument('--input', type=Path, default=DEFAULT_INPUT, help='評価用JSONL')
    p.add_argument('--base-model', type=Path, default=DEFAULT_BASE, help='Base GGUF')
    p.add_argument('--instruct-model', type=Path, default=DEFAULT_INSTRUCT, help='Instruct GGUF')
    p.add_argument('--lora', type=Path, default=None, help='通常のBase+LoRA比較用GGUFアダプター')
    p.add_argument('--lora-fraud-only', type=Path, default=None, help='fraud_only学習LoRA GGUF')
    p.add_argument('--lora-mixed', type=Path, default=None, help='mixed学習LoRA GGUF')
    p.add_argument('--output-dir', type=Path, default=PROJECT / 'results/qwen35_gguf_eval')
    p.add_argument('--n-ctx', type=int, default=8192)
    p.add_argument('--n-gpu-layers', type=int, default=-1, help='全層GPU=-1。メモリ不足時は0や数値を指定')
    p.add_argument('--n-batch', type=int, default=256)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--max-tokens', type=int, default=192)
    p.add_argument('--temperature', type=float, default=0.0)
    p.add_argument('--top-p', type=float, default=1.0)
    p.add_argument('--repeat-penalty', type=float, default=1.03)
    p.add_argument('--lora-scale', type=float, default=1.0)
    p.add_argument('--verbose', action='store_true')
    p.add_argument('--skip-base', action='store_true')
    p.add_argument('--skip-instruct', action='store_true')
    return p


def gguf_main() -> int:
    args = build_parser().parse_args()
    try:
        rows = gguf_load_jsonl(args.input)
        gguf_log(f'評価データ: {args.input} ({len(rows)}件)')
        gguf_log(f'正解ラベル内訳: fraud={sum(r["gold_label"] == "fraud" for r in rows)}, normal={sum(r["gold_label"] == "normal" for r in rows)}')
        conditions: list[tuple[str, Path, Path | None]] = []
        if not args.skip_base:
            conditions.append(('base', args.base_model, None))
        if args.lora:
            conditions.append(('base_plus_lora', args.base_model, args.lora))
        if args.lora_fraud_only:
            conditions.append(('base_plus_fraud_only_lora', args.base_model, args.lora_fraud_only))
        if args.lora_mixed:
            conditions.append(('base_plus_mixed_lora', args.base_model, args.lora_mixed))
        if not args.skip_instruct:
            conditions.append(('instruct', args.instruct_model, None))
        if not conditions:
            raise ValueError('評価するモデルがありません。')
        results: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {}
        for name, model_path, lora_path in conditions:
            gguf_log(f'===== {name} =====')
            records, metrics = run_model(name, model_path, lora_path, rows, args)
            results[name] = (records, metrics)
            # 1モデル完了ごとに保存し、後続モデルが失敗しても結果を失わない。
            write_outputs(args.output_dir, results, args.input)
            gguf_log(f'{name}: strict_accuracy={gguf_pct(metrics["strict_accuracy"])}, F1={gguf_pct(metrics["f1"])}, valid={gguf_pct(metrics["valid_rate"])}')
        write_outputs(args.output_dir, results, args.input)
        gguf_log(f'評価完了。結果保存先: {args.output_dir}')
        gguf_log('summary.md / summary.json / 各モデルのpredictions.csv・predictions.jsonlを確認してください。')
        return 0
    except KeyboardInterrupt:
        gguf_log('中断されました。途中までの結果は、モデル条件が完了していれば保存済みです。')
        return 130
    except Exception as exc:
        print(f'エラー: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1


# ============================================================================
# instruct-vs-lora: Instruct vs Base+LoRA 比較（旧 evaluate_qwen35_instruct_vs_trained_lora_fixed.py）
# ============================================================================
# Qwen3.5-4B IT/Instruct vs Base+LoRA 特殊詐欺検知モデル評価
#
# 実行方法は次のコマンドを実行するだけ:
#     python evaluate.py instruct-vs-lora
#
# 外部コマンド、pipインストール、コマンドライン引数は不要。
# 必要条件: IT/Instruct Q4 GGUF、学習時Base Q4 GGUF、学習済みLoRA GGUF、llama-cpp-python。
# 評価用72件は、指定場所にファイルがなければこのスクリプト内の内蔵データを使用する。

# ============================================================================
# 設定：IT/Instructモデル単体と、Base Q4 + 学習済みLoRAを比較する。
# ITモデル候補を自動検出できない場合は、INSTRUCT_Q4_PATHを実際のファイル名に変更。
# ============================================================================
PROJECT_DIR = Path('/home/tokusagi/tokushusagi')
BASE_FOR_LORA_PATH = PROJECT_DIR / 'model/Qwen3.5-4B-Base.Q4_K_M.gguf'
INSTRUCT_Q4_PATH = PROJECT_DIR / 'model/Qwen3.5-4B-Instruct-Q4_K_M.gguf'
LORA_GGUF_PATH = PROJECT_DIR / 'model/Qwen3.5-4B-Base-lora-f16.gguf'
EVAL_JSONL_CANDIDATES = [
    PROJECT_DIR / 'data/independent_fraud_evaluation_qwen35.jsonl',
    PROJECT_DIR / 'qwen35_gguf_eval_promptwise_package/data/independent_fraud_evaluation_qwen35.jsonl',
    Path(__file__).resolve().parent / 'independent_fraud_evaluation_qwen35.jsonl',
]
OUTPUT_DIR = PROJECT_DIR / 'results/eval72_instruct_vs_trained_lora'

N_CTX = 8192
N_GPU_LAYERS = -1
N_BATCH = 256  # 共有GPU環境でのメモリ負荷を抑えるため512ではなく256
N_THREADS = min(16, max(4, (os.cpu_count() or 8) // 2))
TEMPERATURE = 0.0
TOP_P = 1.0
SEED = 42
INITIAL_MAX_TOKENS = 160
RETRY_MAX_TOKENS = 256   # 形式が切れた場合のみ1回再試行（長い思考出力による遅延を抑える）
REPEAT_PENALTY = 1.03
TRY_DISABLE_THINKING = True
SAVE_RAW_RESPONSE = True

# 評価用データの圧縮埋め込み。外部JSONLが存在すればそちらを優先する。
_EMBEDDED_TEST_B64 = (
    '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'
)

LABEL_FRAUD = 'fraud'
LABEL_NON_FRAUD = 'non_fraud'
LABEL_HOLD = 'hold'
LABEL_UNKNOWN = 'unknown'


def ivl_log(msg: str) -> None:
    print(f'[{datetime.now().strftime("%H:%M:%S")}] {msg}', flush=True)


def load_eval_rows() -> tuple[list[dict[str, Any]], str]:
    for path in EVAL_JSONL_CANDIDATES:
        if path.is_file():
            rows = parse_jsonl(path.read_text(encoding='utf-8'))
            return rows, str(path)
    embedded = zlib.decompress(base64.b64decode(''.join(_EMBEDDED_TEST_B64.split()))).decode('utf-8')
    return parse_jsonl(embedded), 'スクリプト内蔵の独立評価データ（72件・合成データ）'


def parse_jsonl(text: str) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f'評価データの{line_no}行目が不正です: {exc}') from exc
        if not isinstance(item, dict) or not isinstance(item.get('messages'), list):
            raise ValueError(f'評価データの{line_no}行目にmessages配列がありません。')
        if not any(m.get('role') == 'user' and isinstance(m.get('content'), str) for m in item['messages']):
            raise ValueError(f'評価データの{line_no}行目にuserメッセージがありません。')
        rows.append(item)
    if not rows:
        raise ValueError('評価データが0件です。')
    return rows


def get_user_prompt(item: dict[str, Any]) -> str:
    for message in item.get('messages', []):
        if message.get('role') == 'user' and isinstance(message.get('content'), str):
            return message['content'].strip()
    return ''


def clean_text(text: str) -> str:
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.I | re.S)
    text = text.replace('<think>', '').replace('</think>', '')
    text = re.sub(r'<\|[^|]+\|>', '', text)
    return text.strip()


def ivl_parse_prediction(text: str) -> tuple[str, int | None, str, bool]:
    """Return label, score, reason and whether required output fields were parsed."""
    cleaned = clean_text(text)
    label_match = re.search(r'判定\s*[:：]\s*([^\n\r]+)', cleaned)
    label_line = label_match.group(1).strip() if label_match else (cleaned.splitlines()[0].strip() if cleaned else '')
    label_scope = label_line if label_match else cleaned[:700]
    # Order matters: low-risk/hold must be checked before generic words such as 詐欺.
    if any(s in label_scope for s in ('現時点では判断保留', '判断保留', '保留', '判断できない', '情報不足', '不明', 'unknown', 'hold')):
        label = LABEL_HOLD
    elif any(s in label_scope for s in ('疑いは低い', '可能性は低い', '非詐欺', '詐欺ではない', '低リスク', 'non_fraud', 'non-fraud')):
        label = LABEL_NON_FRAUD
    elif any(s in label_scope for s in ('疑いが高い', '可能性が高い', '特殊詐欺', '詐欺', '高リスク', 'fraud')):
        label = LABEL_FRAUD
    else:
        label = LABEL_UNKNOWN

    score_match = re.search(r'(?:割合|リスクスコア|危険度スコア|詐欺(?:である)?可能性)\s*[:：]\s*(\d{1,3})\s*%?', cleaned)
    score = max(0, min(100, int(score_match.group(1)))) if score_match else None
    reason_match = re.search(r'理由\s*[:：]\s*(.*)', cleaned, flags=re.S)
    reason = reason_match.group(1).strip()[:1200] if reason_match else ''
    required_format_ok = bool(label_match and score is not None and reason and label != LABEL_UNKNOWN)
    return label, score, reason, required_format_ok


def ivl_load_model(model_path: Path, lora_path: Path | None):
    if not model_path.is_file():
        raise FileNotFoundError(f'Baseモデルが見つかりません: {model_path}')
    if lora_path is not None and not lora_path.is_file():
        raise FileNotFoundError(f'LoRA GGUFが見つかりません: {lora_path}')
    try:
        from llama_cpp import Llama
    except ImportError as exc:
        raise RuntimeError('現在のPython環境に llama-cpp-python がありません。評価用のvenvを有効にして、このPythonファイルを実行してください。') from exc
    kwargs = dict(
        model_path=str(model_path),
        n_ctx=N_CTX,
        n_gpu_layers=N_GPU_LAYERS,
        n_batch=N_BATCH,
        n_threads=N_THREADS,
        verbose=False,
    )
    if lora_path is not None:
        kwargs['lora_path'] = str(lora_path)
        kwargs['lora_scale'] = 1.0
    ivl_log(f'モデルを読み込み中: {model_path.name}' + (f' + {lora_path.name}' if lora_path else '（Baseのみ）'))
    try:
        llm = Llama(**kwargs)
    except Exception as exc:
        detail = str(exc)
        if lora_path is not None:
            raise RuntimeError(
                'LoRAを読み込めませんでした。BaseとLoRAの組み合わせ、GGUF変換、Qwen3.5対応版llama.cppを確認してください。\n'
                f'Base: {model_path}\nLoRA: {lora_path}\n元エラー: {detail}'
            ) from exc
        raise
    return llm


def invoke(llm, prompt: str, max_tokens: int) -> tuple[dict[str, Any], bool]:
    params = dict(
        messages=[{'role': 'user', 'content': prompt}],
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_tokens=max_tokens,
        seed=SEED,
        repeat_penalty=REPEAT_PENALTY,
    )
    if TRY_DISABLE_THINKING:
        try:
            result = llm.create_chat_completion(**params, chat_template_kwargs={'enable_thinking': False})
            used_disable_thinking = True
        except TypeError as exc:
            # Compatibility fallback for old llama-cpp-python versions.
            if 'chat_template_kwargs' not in str(exc) and 'unexpected keyword' not in str(exc):
                raise
            result = llm.create_chat_completion(**params)
            used_disable_thinking = False
    else:
        result = llm.create_chat_completion(**params)
        used_disable_thinking = False
    choice = result.get('choices', [{}])[0]
    raw = (choice.get('message') or {}).get('content') or ''
    usage = result.get('usage') or {}
    return ({
        'response': clean_text(raw),
        'finish_reason': choice.get('finish_reason'),
        'prompt_tokens': usage.get('prompt_tokens'),
        'completion_tokens': usage.get('completion_tokens'),
    }, used_disable_thinking)


def infer_one(llm, prompt: str) -> dict[str, Any]:
    started = time.perf_counter()
    retries = 0
    thinking_disabled = False
    try:
        result, thinking_disabled = invoke(llm, prompt, INITIAL_MAX_TOKENS)
        elapsed = time.perf_counter() - started
        if result['finish_reason'] == 'length':
            retries = 1
            retry_started = time.perf_counter()
            retry, thinking_disabled_retry = invoke(llm, prompt, RETRY_MAX_TOKENS)
            elapsed += time.perf_counter() - retry_started
            result = retry
            thinking_disabled = thinking_disabled or thinking_disabled_retry
        label, score, reason, format_ok = ivl_parse_prediction(result['response'])
        return {
            'predicted_label': label,
            'risk_score': score,
            'reason': reason,
            'response': result['response'] if SAVE_RAW_RESPONSE else '',
            'elapsed_sec': round(elapsed, 4),
            'prompt_tokens': result['prompt_tokens'],
            'completion_tokens': result['completion_tokens'],
            'finish_reason': result['finish_reason'],
            'retry_count': retries,
            'output_format_ok': format_ok,
            'thinking_disabled': thinking_disabled,
            'inference_error': '',
        }
    except Exception as exc:
        return {
            'predicted_label': LABEL_UNKNOWN, 'risk_score': None,
            'reason': f'{type(exc).__name__}: {exc}', 'response': '',
            'elapsed_sec': round(time.perf_counter() - started, 4),
            'prompt_tokens': None, 'completion_tokens': None,
            'finish_reason': 'error', 'retry_count': retries,
            'output_format_ok': False, 'thinking_disabled': thinking_disabled,
            'inference_error': f'{type(exc).__name__}: {exc}',
        }


def normalize_gold(value: Any) -> str:
    x = str(value or '').strip().lower().replace('-', '_')
    if x in ('fraud', 'scam', '詐欺'):
        return LABEL_FRAUD
    if x in ('non_fraud', 'nonfraud', 'not_fraud', '非詐欺'):
        return LABEL_NON_FRAUD
    if x in ('hold', 'unknown', '保留', '判断保留'):
        return LABEL_HOLD if x != 'unknown' else LABEL_UNKNOWN
    return x or LABEL_UNKNOWN


def ivl_safe_div(n: int, d: int) -> float | None:
    return round(n / d, 4) if d else None


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    if len(values) == 1:
        return round(values[0], 4)
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    val = values[lo] if lo == hi else values[lo] * (hi - pos) + values[hi] * (pos - lo)
    return round(val, 4)


def ivl_calculate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    complete = [r for r in rows if r.get('set_type') == 'complete' and r.get('gold_label_norm') in (LABEL_FRAUD, LABEL_NON_FRAUD)]
    partial = [r for r in rows if r.get('set_type') == 'partial']
    tp = sum(r['gold_label_norm'] == LABEL_FRAUD and r['predicted_label'] == LABEL_FRAUD for r in complete)
    fp = sum(r['gold_label_norm'] == LABEL_NON_FRAUD and r['predicted_label'] == LABEL_FRAUD for r in complete)
    fraud_n = sum(r['gold_label_norm'] == LABEL_FRAUD for r in complete)
    nonfraud_n = sum(r['gold_label_norm'] == LABEL_NON_FRAUD for r in complete)
    fn = fraud_n - tp  # 詐欺以外の出力（非詐欺・保留・unknown・エラー）は厳格Recallでは未検知扱い
    tn = nonfraud_n - fp  # 二値の「詐欺アラート有無」視点。内訳は下で別集計する
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / fraud_n if fraud_n else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    exact_correct = sum(r['predicted_label'] == r['gold_label_norm'] for r in complete)
    complete_preds = Counter(r['predicted_label'] for r in complete)
    partial_preds = Counter(r['predicted_label'] for r in partial)
    true_fraud_hold = sum(r['gold_label_norm'] == LABEL_FRAUD and r['predicted_label'] == LABEL_HOLD for r in complete)
    actionable_recall = (tp + true_fraud_hold) / fraud_n if fraud_n else 0.0
    valid_latencies = [float(r['elapsed_sec']) for r in rows if r.get('elapsed_sec') is not None]
    by_label = Counter((r['set_type'], r['gold_label_norm']) for r in rows)
    format_failures = sum(not r.get('output_format_ok', False) for r in rows)
    length_ends = sum(r.get('finish_reason') == 'length' for r in rows)
    inference_errors = sum(bool(r.get('inference_error')) for r in rows)
    risk_scores = [r['risk_score'] for r in rows if isinstance(r.get('risk_score'), (int, float))]
    return {
        'n_total': len(rows),
        'n_complete': len(complete),
        'n_partial': len(partial),
        'gold_distribution': {f'{a}_{b}': int(v) for (a, b), v in by_label.items()},
        'complete': {
            'strict_exact_accuracy': ivl_safe_div(exact_correct, len(complete)),
            'strict_exact_correct': int(exact_correct),
            'strict_exact_total': len(complete),
            'true_positive': int(tp), 'false_positive': int(fp),
            'false_negative': int(fn), 'true_negative_no_fraud_alert': int(tn),
            'precision': round(precision, 4), 'recall': round(recall, 4), 'f1': round(f1, 4),
            'false_positive_rate': ivl_safe_div(fp, nonfraud_n),
            'false_negative_rate': ivl_safe_div(fn, fraud_n),
            'recall_if_hold_goes_to_manual_review': round(actionable_recall, 4),
            'prediction_label_counts': dict(complete_preds),
            'note': 'TP/FP/FN/TNは詐欺アラートの有無として算出。unknown/holdは厳格な正解率では不正解、詐欺Recallでは未検知として扱う。',
        },
        'partial': {
            'gold_label_counts': dict(Counter(r['gold_label_norm'] for r in partial)),
            'prediction_label_counts': dict(partial_preds),
            'fraud_predicted': int(partial_preds.get(LABEL_FRAUD, 0)),
            'non_fraud_predicted': int(partial_preds.get(LABEL_NON_FRAUD, 0)),
            'hold_predicted': int(partial_preds.get(LABEL_HOLD, 0)),
            'unknown_predicted': int(partial_preds.get(LABEL_UNKNOWN, 0)),
            'exact_match_to_test_label': ivl_safe_div(sum(r['predicted_label'] == r['gold_label_norm'] for r in partial), len(partial)),
            'note': '評価JSONLの途中会話12件の正解ラベルがholdである場合、exact_matchは保留判定率を表す。2択へ変更した場合はこの指標を目標値として解釈しない。',
        },
        'output_quality': {
            'format_incomplete_count': int(format_failures),
            'finish_reason_length_count': int(length_ends),
            'inference_error_count': int(inference_errors),
            'retry_count': int(sum(r.get('retry_count', 0) for r in rows)),
            'think_disable_supported_count': int(sum(bool(r.get('thinking_disabled')) for r in rows)),
        },
        'latency_sec': {
            'mean': round(statistics.mean(valid_latencies), 4) if valid_latencies else None,
            'median': percentile(valid_latencies, 0.50),
            'p95': percentile(valid_latencies, 0.95),
            'total_inference_time': round(sum(valid_latencies), 4),
        },
        'mean_reported_risk_score_not_calibrated_probability': round(statistics.mean(risk_scores), 2) if risk_scores else None,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        'condition','model_name','lora_name','case_id','set_type','gold_label','gold_label_norm','scenario_type',
        'predicted_label','risk_score','output_format_ok','elapsed_sec','finish_reason',
        'retry_count','prompt_tokens','completion_tokens','reason','response','inference_error'
    ]
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def metrics_from_csv(path: Path, condition: str | None = None) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        with path.open('r', encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        if condition:
            rows = [r for r in rows if r.get('condition') == condition]
        if not rows:
            return None
        normalized = []
        for r in rows:
            pred = str(r.get('predicted_label', LABEL_UNKNOWN) or LABEL_UNKNOWN)
            normalized.append({
                **r,
                'set_type': r.get('set_type', 'unknown'),
                'gold_label_norm': normalize_gold(r.get('gold_label')),
                'predicted_label': pred if pred in (LABEL_FRAUD, LABEL_NON_FRAUD, LABEL_HOLD, LABEL_UNKNOWN) else LABEL_UNKNOWN,
                'risk_score': (float(r['risk_score']) if r.get('risk_score') not in (None, '', 'nan', 'NaN') else None),
                'elapsed_sec': (float(r['elapsed_sec']) if r.get('elapsed_sec') not in (None, '', 'nan', 'NaN') else None),
                'output_format_ok': str(r.get('output_format_ok', '')).lower() in ('true','1'),
                'retry_count': int(r.get('retry_count', 0) or 0),
                'inference_error': r.get('inference_error', ''),
            })
        return ivl_calculate_metrics(normalized)
    except Exception:
        return None


def ivl_pct(x: Any) -> str:
    return 'N/A' if x is None else f'{float(x)*100:.1f}%'


def choose_instruct_model_path() -> Path:
    """Prefer known filenames; if needed, auto-detect a non-Base Q4 GGUF."""
    if INSTRUCT_Q4_PATH.is_file():
        return INSTRUCT_Q4_PATH

    model_dir = PROJECT_DIR / 'model'
    if not model_dir.is_dir():
        raise FileNotFoundError(f'モデルフォルダが見つかりません: {model_dir}')
    files = sorted(model_dir.glob('*.gguf'))
    candidates = []
    for path in files:
        name = path.name.lower()
        if not re.search(r'qwen3[._-]5[._-]4b', name):
            continue
        if any(term in name for term in ('base', 'lora', 'mmproj', 'vision', 'draft')):
            continue
        # A quantized chat/instruct model needs a quantized GGUF, not an F16/F32 copy.
        if any(term in name for term in ('q4', 'q5', 'q6', 'q8', 'iq')):
            candidates.append(path)
    if len(candidates) == 1:
        return candidates[0]
    all_gguf = '\n'.join(f'  - {p.name}' for p in files) or '  （GGUFファイルなし）'
    if candidates:
        cand_text = '\n'.join(f'  - {p.name}' for p in candidates)
        raise FileNotFoundError(
            'IT/Instruct候補が複数見つかりました。スクリプト冒頭の INSTRUCT_Q4_PATH に使用する1つを指定してください。\n'
            f'候補:\n{cand_text}\n\nmodel/内のGGUF:\n{all_gguf}'
        )
    raise FileNotFoundError(
        'IT/InstructモデルのQ4 GGUFが見つかりません。IT/InstructのGGUFを model/ に置き、'
        'スクリプト冒頭の INSTRUCT_Q4_PATH を実ファイル名に合わせてください。\n'
        f'確認したフォルダ: {model_dir}\nmodel/内のGGUF:\n{all_gguf}'
    )


def write_report(summary: dict[str, Any]) -> None:
    names = {
        'instruct_q4': 'Qwen3.5-4B IT/Instruct（Q4、追加学習なし）',
        'base_q4_plus_trained_lora': 'Qwen3.5-4B-Base（Q4）＋学習済みLoRA',
    }
    lines = [
        'Qwen3.5-4B IT/Instruct vs Base+LoRA 特殊詐欺検知評価',
        f"作成日時: {summary['created_at']}",
        f"評価データ: {summary['evaluation_data']}",
        f"データ件数: {summary['n_eval_cases']}件（完了会話60件・途中会話12件を想定）",
        '',
        '比較条件:',
        f"・IT/Instruct単体: {summary['models']['instruct_q4']}",
        f"・Base+LoRA: {summary['models']['base_q4_plus_trained_lora']['base']} + {summary['models']['base_q4_plus_trained_lora']['lora']}",
        '・両条件に同じ評価入力と同じ生成設定を使用。',
        '・これは「IT/Instructモデル単体」と「Baseモデル＋LoRA」の実用候補比較であり、LoRAだけの効果を分離する比較ではない。',
        '', '【完了会話：詐欺検知指標】',
    ]
    for cond, m in summary['conditions'].items():
        c, p, q, l = m['complete'], m['partial'], m['output_quality'], m['latency_sec']
        lines.extend([
            f"\n[{names.get(cond, cond)}]",
            f"正解率（厳格一致）: {ivl_pct(c['strict_exact_accuracy'])} ({c['strict_exact_correct']}/{c['strict_exact_total']})",
            f"適合率: {ivl_pct(c['precision'])}", f"再現率: {ivl_pct(c['recall'])}", f"F1: {ivl_pct(c['f1'])}",
            f"誤検知率: {ivl_pct(c['false_positive_rate'])}", f"見逃し率: {ivl_pct(c['false_negative_rate'])}",
            f"TP/FP/FN/TN: {c['true_positive']}/{c['false_positive']}/{c['false_negative']}/{c['true_negative_no_fraud_alert']}",
            f"予測ラベル内訳（完了会話）: {c['prediction_label_counts']}",
            f"途中会話の予測内訳: {p['prediction_label_counts']}",
            f"出力形式不備: {q['format_incomplete_count']}件、生成上限到達: {q['finish_reason_length_count']}件、推論エラー: {q['inference_error_count']}件",
            f"平均推論時間: {l['mean']}秒、中央値: {l['median']}秒、P95: {l['p95']}秒",
        ])
    lines.extend([
        '', '解釈上の注意:',
        '・72件は合成会話データであり、実電話の性能を保証しない。',
        '・危険度スコアは校正された実確率ではない。',
        '・途中会話12件は評価ラベルが「hold」であるため、2択モデルでは詐欺判定の件数だけで良否を判断しない。',
        '・IT/InstructモデルとBaseモデルでは初期重みが異なるため、比較結果をLoRA学習だけの因果効果とは解釈しない。',
    ])
    (OUTPUT_DIR / 'evaluation_report.txt').write_text('\n'.join(lines), encoding='utf-8')


def write_poster_table(summary: dict[str, Any]) -> None:
    """Write a poster-ready CSV and Markdown table based on actual completed inference results."""
    names = {
        'instruct_q4': 'IT/Instruct Q4（追加学習なし）',
        'base_q4_plus_trained_lora': 'Base Q4＋学習済みLoRA',
    }
    metric_rows = [
        ('適合率', 'precision', 'percent'),
        ('再現率', 'recall', 'percent'),
        ('F1スコア', 'f1', 'percent'),
        ('誤検知率（FPR）', 'false_positive_rate', 'percent'),
        ('見逃し率（FNR）', 'false_negative_rate', 'percent'),
    ]
    table = []
    for label, key, kind in metric_rows:
        row = {'指標': label}
        for cond in ('instruct_q4', 'base_q4_plus_trained_lora'):
            c = summary['conditions'][cond]['complete']
            val = c.get(key)
            row[names[cond]] = 'N/A' if val is None else f'{val*100:.1f}%'
        table.append(row)
    for label, key in [('平均推論時間（秒）', 'mean'), ('P95推論時間（秒）', 'p95')]:
        row = {'指標': label}
        for cond in ('instruct_q4', 'base_q4_plus_trained_lora'):
            val = summary['conditions'][cond]['latency_sec'].get(key)
            row[names[cond]] = 'N/A' if val is None else f'{val:.2f}'
        table.append(row)
    for label, field in [('途中会話の予測内訳', 'prediction_label_counts')]:
        row = {'指標': label}
        for cond in ('instruct_q4', 'base_q4_plus_trained_lora'):
            row[names[cond]] = json.dumps(summary['conditions'][cond]['partial'][field], ensure_ascii=False)
        table.append(row)
    for label, field in [('出力形式不備（件）', 'format_incomplete_count'), ('生成上限到達（件）', 'finish_reason_length_count'), ('推論エラー（件）', 'inference_error_count')]:
        row = {'指標': label}
        for cond in ('instruct_q4', 'base_q4_plus_trained_lora'):
            row[names[cond]] = str(summary['conditions'][cond]['output_quality'][field])
        table.append(row)

    csv_path = OUTPUT_DIR / 'poster_comparison_table.csv'
    with csv_path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['指標', names['instruct_q4'], names['base_q4_plus_trained_lora']])
        writer.writeheader(); writer.writerows(table)
    md = [
        '| 指標 | IT/Instruct Q4（追加学習なし） | Base Q4＋学習済みLoRA |',
        '|---|---:|---:|',
    ]
    for row in table:
        md.append(f"| {row['指標']} | {row[names['instruct_q4']]} | {row[names['base_q4_plus_trained_lora']]} |")
    md.extend([
        '', '実験条件：同じ合成評価会話72件（完了60件、途中会話12件）を使用。',
        '注意：これはIT/Instruct単体とBase+LoRAの実用候補比較であり、LoRA学習のみの効果を分離する比較ではない。',
        '72件は合成データであり、実通話での性能を保証しない。',
    ])
    (OUTPUT_DIR / 'poster_comparison_table.md').write_text('\n'.join(md), encoding='utf-8')


def ivl_main() -> int:
    print('=' * 70)
    print('Qwen3.5-4B 評価：IT/Instruct Q4 vs Base Q4 + 学習済みLoRA')
    print('=' * 70)
    ivl_log(f'プロジェクト: {PROJECT_DIR}')
    try:
        instruct_path = choose_instruct_model_path()
    except Exception as exc:
        print(f'\nモデル選択エラー: {exc}')
        return 2
    ivl_log(f'比較A（IT/Instruct）: {instruct_path}')
    ivl_log(f'比較Bのベース: {BASE_FOR_LORA_PATH}')
    ivl_log(f'比較BのLoRA: {LORA_GGUF_PATH}')

    for path, label in [
        (BASE_FOR_LORA_PATH, 'LoRA学習時のBaseモデル'),
        (LORA_GGUF_PATH, '学習済みLoRAアダプター'),
    ]:
        if not path.is_file():
            print(f'\n必要なファイルが見つかりません（{label}）: {path}')
            if path.parent.is_dir():
                print('model/内のGGUF:')
                for p in sorted(path.parent.glob('*.gguf')):
                    print(f'  - {p.name}')
            return 2

    rows, data_source = load_eval_rows()
    counts = Counter((r.get('set_type', 'unknown'), normalize_gold(r.get('gold_label'))) for r in rows)
    ivl_log(f'生成上限: 初回{INITIAL_MAX_TOKENS}トークン、切断時の再試行{RETRY_MAX_TOKENS}トークン')
    ivl_log(f'評価データ: {data_source}')
    ivl_log(f'評価件数: {len(rows)}')
    ivl_log(f'内訳: {dict(counts)}')
    if len(rows) != 72:
        ivl_log('警告：評価データが72件ではありません。想定と異なるデータの可能性があります。')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    conditions = [
        ('instruct_q4', instruct_path, None),
        ('base_q4_plus_trained_lora', BASE_FOR_LORA_PATH, LORA_GGUF_PATH),
    ]
    for condition, model_path, lora_path in conditions:
        try:
            llm = ivl_load_model(model_path, lora_path)
        except Exception as exc:
            ivl_log(f'エラー: {condition}のモデルを読み込めません: {type(exc).__name__}: {exc}')
            break
        try:
            for idx, item in enumerate(rows, 1):
                prompt = get_user_prompt(item)
                result = infer_one(llm, prompt)
                record = {
                    'condition': condition,
                    'model_name': model_path.name,
                    'lora_name': lora_path.name if lora_path else '',
                    'case_id': item.get('id', f'case_{idx:03d}'),
                    'set_type': item.get('set_type', 'unknown'),
                    'gold_label': item.get('gold_label', 'unknown'),
                    'gold_label_norm': normalize_gold(item.get('gold_label')),
                    'scenario_type': item.get('scenario_type', ''),
                    **result,
                }
                all_rows.append(record)
                write_csv(OUTPUT_DIR / 'predictions_partial.csv', all_rows)
                if idx == 1 or idx % 12 == 0 or idx == len(rows):
                    ivl_log(f'{condition}: {idx}/{len(rows)}件 | 最後の判定={result["predicted_label"]} | {result["elapsed_sec"]}秒')
        finally:
            del llm
            gc.collect()
        write_csv(OUTPUT_DIR / 'predictions_partial.csv', all_rows)

    expected_n = len(rows) * len(conditions)
    if len(all_rows) != expected_n:
        write_csv(OUTPUT_DIR / 'predictions_partial.csv', all_rows)
        ivl_log(f'評価未完了：{len(all_rows)}行／想定{expected_n}行。途中結果は保存されています。')
        return 3

    pred_path = OUTPUT_DIR / 'benchmark_predictions.csv'
    write_csv(pred_path, all_rows)
    summary: dict[str, Any] = {
        'created_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'evaluation_data': data_source,
        'n_eval_cases': len(rows),
        'notice': '72件は合成会話データ。IT/Instruct単体とBase+LoRAの実用候補比較であり、LoRAだけの因果効果を分離しない。スコアは実確率として校正されていない。',
        'models': {
            'instruct_q4': str(instruct_path),
            'base_q4_plus_trained_lora': {'base': str(BASE_FOR_LORA_PATH), 'lora': str(LORA_GGUF_PATH)},
        },
        'generation_settings': {
            'n_ctx': N_CTX, 'n_gpu_layers': N_GPU_LAYERS, 'n_batch': N_BATCH,
            'temperature': TEMPERATURE, 'initial_max_tokens': INITIAL_MAX_TOKENS,
            'retry_max_tokens_if_truncated': RETRY_MAX_TOKENS,
            'try_disable_thinking': TRY_DISABLE_THINKING, 'seed': SEED,
        },
        'conditions': {},
    }
    for condition, _, _ in conditions:
        subset = [r for r in all_rows if r['condition'] == condition]
        summary['conditions'][condition] = ivl_calculate_metrics(subset)
    (OUTPUT_DIR / 'benchmark_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    write_report(summary)
    write_poster_table(summary)
    try:
        (OUTPUT_DIR / 'predictions_partial.csv').unlink(missing_ok=True)
    except Exception:
        pass

    condition_names = {
        'instruct_q4': 'IT/Instruct Q4（追加学習なし）',
        'base_q4_plus_trained_lora': 'Base Q4＋学習済みLoRA',
    }
    for condition, _, _ in conditions:
        m = summary['conditions'][condition]
        c, p, q, l = m['complete'], m['partial'], m['output_quality'], m['latency_sec']
        print(f'\n【{condition_names[condition]}】')
        print(f"完了会話: 適合率{ivl_pct(c['precision'])} / 再現率{ivl_pct(c['recall'])} / F1 {ivl_pct(c['f1'])}")
        print(f"誤検知率{ivl_pct(c['false_positive_rate'])} / 見逃し率{ivl_pct(c['false_negative_rate'])}")
        print(f"途中会話の予測: {p['prediction_label_counts']}")
        print(f"出力形式不備{q['format_incomplete_count']}件 / 生成上限到達{q['finish_reason_length_count']}件 / 推論エラー{q['inference_error_count']}件")
        print(f"平均推論時間{l['mean']}秒 / P95 {l['p95']}秒")
    print('\n評価完了。保存先:')
    for filename in ['benchmark_predictions.csv', 'benchmark_summary.json', 'evaluation_report.txt', 'poster_comparison_table.csv', 'poster_comparison_table.md']:
        print(f'  {OUTPUT_DIR / filename}')
    print('\n重要：IT/InstructモデルとBase+LoRAは初期重みが異なるため、結果をLoRA学習だけの効果と解釈しないでください。')
    return 0


def ivl_entry() -> int:
    try:
        return ivl_main()
    except KeyboardInterrupt:
        print('\n中断されました。途中結果が predictions_partial.csv に保存されていれば利用できます。', file=sys.stderr)
        return 130
    except Exception as exc:
        print(f'\nエラー: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1


# ============================================================================
# コマンド振り分け
# ============================================================================

def _run_command(commands: dict, argv: list[str] | None, prog: str, usage: str) -> int:
    """``python {prog} <command> [options]`` を各セクションのmainへ振り分ける。"""
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(usage)
        return 0 if argv else 2
    command, rest = argv[0], argv[1:]
    if command not in commands:
        print(f"[ERROR] 不明なコマンドです: {command}\n", file=sys.stderr)
        print(usage, file=sys.stderr)
        return 2
    # 各セクションの argparse がそのまま sys.argv を読めるようにする
    sys.argv = [f"{prog} {command}", *rest]
    return commands[command]()


USAGE = """usage: python evaluate.py <command> [options]

commands:
  openai-api        OpenAI互換API(LM Studio/vLLM)で二択評価 (旧 evaluate_fraud_calls.py)
  hf-local          Transformers+PEFTでローカル評価 (旧 evaluate_local.py)
  q6k-http          llama.cpp /completion APIで評価 (旧 evaluate_q6k_http.py)
  q6k-chat          llama.cpp Chat Completions APIで評価 (旧 evaluate_q6k_chat_http.py)
  qwen35-gguf       llama-cpp-pythonでBase/Instruct/LoRAのGGUFを比較 (旧 evaluate_qwen35_gguf.py)
  instruct-vs-lora  Instruct vs Base+LoRA の72件比較 (旧 evaluate_qwen35_instruct_vs_trained_lora_fixed.py)

各コマンドのオプション: python evaluate.py <command> --help"""

COMMANDS = {
    "openai-api": fraud_calls_main,
    "hf-local": local_main,
    "q6k-http": q6k_main,
    "q6k-chat": q6k_chat_main,
    "qwen35-gguf": gguf_main,
    "instruct-vs-lora": ivl_entry,
}


def main(argv: list[str] | None = None) -> int:
    return _run_command(COMMANDS, argv, "evaluate.py", USAGE)


if __name__ == "__main__":
    raise SystemExit(main())
