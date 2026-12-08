#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3.5 GGUF / GGUF-LoRA special-fraud evaluation.

Uses llama-cpp-python directly. No Transformers, sklearn, HTTP server, or API.
Input: JSONL, one record per line. Expected fields include gold_label and
conversation (string or list of {speaker/text} or {role/content}).
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

PROJECT = Path('/home/tokusagi/tokushusagi')
DEFAULT_INPUT = PROJECT / 'test_mixed_eval.jsonl'
DEFAULT_BASE = PROJECT / 'model/Qwen3.5-4B-Base.Q4_K_M.gguf'
DEFAULT_INSTRUCT = PROJECT / 'model/Qwen3.5-4B-Instruct-Q4_K_M.gguf'

SYSTEM_PROMPT = '''あなたは電話会話を分類する評価用AIです。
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


def log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def normalize_label(value: Any) -> str | None:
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


def load_jsonl(path: Path) -> list[dict[str, Any]]:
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
                    gold = normalize_label(row[key])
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
                    label = normalize_label(obj[k])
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
        return normalize_label(m.group(1)), None, text[:1000]
    return normalize_label(text), None, text[:1000]


def percentile95(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    # Nearest-rank P95.
    return s[max(0, math.ceil(0.95 * len(s)) - 1)]


def safe_div(a: int, b: int) -> float | None:
    return a / b if b else None


def calculate_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in records if r['pred_label'] in ('fraud', 'normal')]
    tp = sum(r['gold_label'] == 'fraud' and r['pred_label'] == 'fraud' for r in valid)
    fp = sum(r['gold_label'] == 'normal' and r['pred_label'] == 'fraud' for r in valid)
    tn = sum(r['gold_label'] == 'normal' and r['pred_label'] == 'normal' for r in valid)
    fn = sum(r['gold_label'] == 'fraud' and r['pred_label'] == 'normal' for r in valid)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if precision is not None and recall is not None and precision + recall else 0.0
    total = len(records)
    correct = sum(r['gold_label'] == r['pred_label'] for r in records)
    latencies = [float(r['latency_seconds']) for r in records if r.get('latency_seconds') is not None]
    return {
        'total': total,
        'valid_predictions': len(valid),
        'invalid_predictions': total - len(valid),
        'valid_rate': safe_div(len(valid), total),
        'strict_accuracy': safe_div(correct, total),
        'valid_accuracy': safe_div(tp + tn, len(valid)),
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'fpr': safe_div(fp, fp + tn),
        'fnr': safe_div(fn, fn + tp),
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

    log(f'{name}: モデル読み込み開始 ({model_path.name})' + (f' + {lora_path.name}' if lora_path else ''))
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
                        {'role': 'system', 'content': SYSTEM_PROMPT},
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
            log(f'{name}: {i}/{len(rows)} {item["id"]} -> {pred or "判定不能"} ({elapsed:.2f}s, {status})')
    finally:
        try:
            llm.close()
        except Exception:
            pass
        del llm
        gc.collect()

    return records, calculate_metrics(records)


def pct(value: Any) -> str:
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
            f"| {name} | {metrics['total']} | {pct(metrics['valid_rate'])} | {pct(metrics['strict_accuracy'])} | "
            f"{pct(metrics['precision'])} | {pct(metrics['recall'])} | {pct(metrics['f1'])} | "
            f"{pct(metrics['fpr'])} | {pct(metrics['fnr'])} | "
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


def main() -> int:
    args = build_parser().parse_args()
    try:
        rows = load_jsonl(args.input)
        log(f'評価データ: {args.input} ({len(rows)}件)')
        log(f'正解ラベル内訳: fraud={sum(r["gold_label"] == "fraud" for r in rows)}, normal={sum(r["gold_label"] == "normal" for r in rows)}')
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
            log(f'===== {name} =====')
            records, metrics = run_model(name, model_path, lora_path, rows, args)
            results[name] = (records, metrics)
            # 1モデル完了ごとに保存し、後続モデルが失敗しても結果を失わない。
            write_outputs(args.output_dir, results, args.input)
            log(f'{name}: strict_accuracy={pct(metrics["strict_accuracy"])}, F1={pct(metrics["f1"])}, valid={pct(metrics["valid_rate"])}')
        write_outputs(args.output_dir, results, args.input)
        log(f'評価完了。結果保存先: {args.output_dir}')
        log('summary.md / summary.json / 各モデルのpredictions.csv・predictions.jsonlを確認してください。')
        return 0
    except KeyboardInterrupt:
        log('中断されました。途中までの結果は、モデル条件が完了していれば保存済みです。')
        return 130
    except Exception as exc:
        print(f'エラー: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
