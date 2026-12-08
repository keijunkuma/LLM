#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""二択（fraud / normal）で特殊詐欺検知LLMを評価するスクリプト。

入力: JSONL（1行につき1会話）
出力: 会話ごとのCSV、評価指標JSON
接続: LM Studio / vLLM などのOpenAI互換API
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

VALID_LABELS = {"fraud", "normal"}
LABEL_ALIASES = {
    "fraud": "fraud", "scam": "fraud", "詐欺": "fraud", "特殊詐欺": "fraud",
    "normal": "normal", "legitimate": "normal", "non_fraud": "normal",
    "not fraud": "normal", "非詐欺": "normal", "詐欺ではない": "normal", "正常": "normal",
}

SYSTEM_PROMPT = """あなたは、電話会話が特殊詐欺に該当するかを判定する防犯支援システムです。
入力された会話文だけを根拠に、必ず次の二択で判定してください。
- fraud: 特殊詐欺に該当する、または詐欺の疑いがある
- normal: 特殊詐欺に該当しない

会話が途中で終わっていても、保留・不明とは回答せず、その時点で確認できる発言内容から fraud / normal のどちらかを選んでください。
単語が一つ含まれるだけで詐欺と決めつけず、会話全体の文脈を見てください。
入力にない情報やニュース記事の内容を推測で補わないでください。
必ず次のJSONだけを出力してください。前置きやMarkdownは不要です。
{"label":"fraud または normal","confidence":0から100の整数,"reason":"判断理由を日本語で簡潔に"}"""


def normalize_label(value: Any) -> str | None:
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
                label = normalize_label(obj.get("label"))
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


def load_jsonl(path: Path) -> list[dict[str, Any]]:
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
            gold = normalize_label(item.get("gold_label"))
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


def calculate_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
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


def main() -> int:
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
        data = load_jsonl(input_path)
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
                    {"role": "system", "content": SYSTEM_PROMPT},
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

    summary = calculate_metrics(results)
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


if __name__ == "__main__":
    raise SystemExit(main())
