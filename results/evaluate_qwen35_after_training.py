#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3.5-4B 特殊詐欺検知モデル評価スクリプト

実行方法はこのファイルを実行するだけ:
    python evaluate_qwen35_after_training.py

外部コマンド、pipインストール、コマンドライン引数は不要。
必要条件: 学習済みLoRA GGUF、Base Q4 GGUF、llama-cpp-python が利用可能であること。
評価用72件は、指定場所にファイルがなければこのスクリプト内の内蔵データを使用する。
"""
from __future__ import annotations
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
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

# ============================================================================
# 設定：基本的には変更不要。今回の5エポックLoRAを別名で保存した場合は
# LORA_GGUF_PATH だけを正しいGGUFファイルのパスに変更してください。
# ============================================================================
PROJECT_DIR = Path('/home/tokusagi/tokushusagi')
BASE_Q4_PATH = PROJECT_DIR / 'model/Qwen3.5-4B-Base.Q4_K_M.gguf'
LORA_GGUF_PATH = PROJECT_DIR / '/home/tokusagi/tokushusagi/qwenlora 240/Qwen3.5-4B-Base-lora-f16.gguf'
EVAL_JSONL_CANDIDATES = [
    PROJECT_DIR / 'data/independent_fraud_evaluation_qwen35.jsonl',
    PROJECT_DIR / 'qwen35_gguf_eval_promptwise_package/data/independent_fraud_evaluation_qwen35.jsonl',
    Path(__file__).resolve().parent / 'independent_fraud_evaluation_qwen35.jsonl',
]
OUTPUT_DIR = PROJECT_DIR / 'results/eval72_after_training'
PREVIOUS_RESULTS_CSV = PROJECT_DIR / 'results/eval72_q4/benchmark_predictions.csv'

N_CTX = 8192
N_GPU_LAYERS = -1
N_BATCH = 256  # 共有GPU環境でのメモリ負荷を抑えるため512ではなく256
N_THREADS = min(16, max(4, (os.cpu_count() or 8) // 2))
TEMPERATURE = 0.0
TOP_P = 1.0
SEED = 42
INITIAL_MAX_TOKENS = 384
RETRY_MAX_TOKENS = 640   # 回答が生成上限で切れた場合のみ1回再試行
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


def log(msg: str) -> None:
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


def parse_prediction(text: str) -> tuple[str, int | None, str, bool]:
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


def load_model(model_path: Path, lora_path: Path | None):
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
    log(f'モデルを読み込み中: {model_path.name}' + (f' + {lora_path.name}' if lora_path else '（Baseのみ）'))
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
        label, score, reason, format_ok = parse_prediction(result['response'])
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


def safe_div(n: int, d: int) -> float | None:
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


def calculate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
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
            'strict_exact_accuracy': safe_div(exact_correct, len(complete)),
            'strict_exact_correct': int(exact_correct),
            'strict_exact_total': len(complete),
            'true_positive': int(tp), 'false_positive': int(fp),
            'false_negative': int(fn), 'true_negative_no_fraud_alert': int(tn),
            'precision': round(precision, 4), 'recall': round(recall, 4), 'f1': round(f1, 4),
            'false_positive_rate': safe_div(fp, nonfraud_n),
            'false_negative_rate': safe_div(fn, fraud_n),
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
            'exact_match_to_test_label': safe_div(sum(r['predicted_label'] == r['gold_label_norm'] for r in partial), len(partial)),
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
        'condition','case_id','set_type','gold_label','gold_label_norm','scenario_type',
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
        return calculate_metrics(normalized)
    except Exception:
        return None


def pct(x: Any) -> str:
    return 'N/A' if x is None else f'{float(x)*100:.1f}%'


def write_report(summary: dict[str, Any]) -> None:
    lines = [
        'Qwen3.5-4B 特殊詐欺検知モデル評価レポート',
        f"作成日時: {summary['created_at']}",
        f"評価データ: {summary['evaluation_data']}",
        f"データ件数: {summary['n_eval_cases']}件（完了会話60件・途中会話12件を想定）",
        '',
        '【完了会話：詐欺検知指標】',
    ]
    for cond, m in summary['conditions'].items():
        c = m['complete']; p = m['partial']; q = m['output_quality']; l = m['latency_sec']
        lines.extend([
            f"\n[{cond}]",
            f"正解率（厳格一致）: {pct(c['strict_exact_accuracy'])} ({c['strict_exact_correct']}/{c['strict_exact_total']})",
            f"適合率: {pct(c['precision'])}", f"再現率: {pct(c['recall'])}", f"F1: {pct(c['f1'])}",
            f"誤検知率: {pct(c['false_positive_rate'])}", f"見逃し率: {pct(c['false_negative_rate'])}",
            f"TP/FP/FN/TN: {c['true_positive']}/{c['false_positive']}/{c['false_negative']}/{c['true_negative_no_fraud_alert']}",
            f"予測ラベル内訳（完了）: {c['prediction_label_counts']}",
            f"途中会話の予測内訳: {p['prediction_label_counts']}",
            f"出力形式不備: {q['format_incomplete_count']}件、生成上限到達: {q['finish_reason_length_count']}件、推論エラー: {q['inference_error_count']}件",
            f"平均推論時間: {l['mean']}秒、中央値: {l['median']}秒、P95: {l['p95']}秒",
        ])
    if summary.get('previous_result_comparison'):
        lines.extend(['', '【過去の評価CSVとの参考比較（同じ評価データの可能性あり。設定差に注意）】'])
        for name, val in summary['previous_result_comparison'].items():
            lines.append(f'{name}: {val}')
    lines.extend([
        '', '注意事項:',
        '・72件は合成会話データであり、実際の電話での性能を保証しない。',
        '・危険度スコアは校正された実確率ではない。',
        '・途中会話の正解ラベルがholdである評価版では、2択判定モデルの値と単純比較しない。',
        '・この比較ではBase Q4とLoRAアダプターを同一入力・同一生成設定で評価した。',
    ])
    (OUTPUT_DIR / 'evaluation_report.txt').write_text('\n'.join(lines), encoding='utf-8')


def main() -> int:
    print('=' * 68)
    print('Qwen3.5-4B 学習後評価：Base Q4 vs 学習済みLoRA')
    print('=' * 68)
    log(f'プロジェクト: {PROJECT_DIR}')
    log(f'Base Q4: {BASE_Q4_PATH}')
    log(f'学習済みLoRA: {LORA_GGUF_PATH}')
    log('注意：LORA_GGUF_PATHが今回学習したモデルの出力先であることを確認してください。')

    if not BASE_Q4_PATH.is_file():
        candidates = list((PROJECT_DIR / 'model').glob('*.gguf')) if (PROJECT_DIR / 'model').is_dir() else []
        print(f'\nエラー: Base Q4ファイルが見つかりません。設定値を確認してください: {BASE_Q4_PATH}')
        if candidates:
            print('model/内で見つかったGGUF:')
            for p in candidates:
                print(f'  - {p.name}')
        return 2
    if not LORA_GGUF_PATH.is_file():
        candidates = []
        for d in [PROJECT_DIR / 'model', PROJECT_DIR / 'outputs', PROJECT_DIR / 'unsloth_outputs']:
            if d.is_dir():
                candidates.extend(d.rglob('*.gguf'))
        print(f'\nエラー: 学習済みLoRA GGUFが見つかりません: {LORA_GGUF_PATH}')
        if candidates:
            print('関連しそうなGGUF:')
            for p in candidates[:40]:
                print(f'  - {p}')
        print('このPythonファイルの設定欄で、今回の学習済みLoRA GGUFのパスを指定してください。')
        return 2

    rows, data_source = load_eval_rows()
    counts = Counter((r.get('set_type', 'unknown'), normalize_gold(r.get('gold_label'))) for r in rows)
    log(f'評価データ: {data_source}')
    log(f'評価件数: {len(rows)}')
    log(f'内訳: {dict(counts)}')
    if len(rows) != 72:
        log('警告：評価データが72件ではありません。想定と異なるデータの可能性があります。')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    conditions = [
        ('base_q4', BASE_Q4_PATH, None),
        ('trained_lora_q4', BASE_Q4_PATH, LORA_GGUF_PATH),
    ]
    for condition, model_path, lora_path in conditions:
        try:
            llm = load_model(model_path, lora_path)
        except Exception as exc:
            log(f'エラー: {condition}のモデルを読み込めません: {type(exc).__name__}: {exc}')
            # Stop rather than silently compare an incomplete model condition.
            break
        try:
            for idx, item in enumerate(rows, 1):
                prompt = get_user_prompt(item)
                result = infer_one(llm, prompt)
                record = {
                    'condition': condition,
                    'case_id': item.get('id', f'case_{idx:03d}'),
                    'set_type': item.get('set_type', 'unknown'),
                    'gold_label': item.get('gold_label', 'unknown'),
                    'gold_label_norm': normalize_gold(item.get('gold_label')),
                    'scenario_type': item.get('scenario_type', ''),
                    **result,
                }
                all_rows.append(record)
                # Write incremental progress after each case, so interruption won't lose all results.
                write_csv(OUTPUT_DIR / 'predictions_partial.csv', all_rows)
                if idx == 1 or idx % 12 == 0 or idx == len(rows):
                    log(f'{condition}: {idx}/{len(rows)}件 | 最後の判定={result["predicted_label"]} | {result["elapsed_sec"]}秒')
        finally:
            del llm
            gc.collect()
        # Save after each condition, including current partial history.
        write_csv(OUTPUT_DIR / 'predictions_partial.csv', all_rows)

    # If one condition failed or returned too few rows, do not pretend the comparison completed.
    expected_n = len(rows) * len(conditions)
    if len(all_rows) != expected_n:
        write_csv(OUTPUT_DIR / 'predictions_partial.csv', all_rows)
        log(f'評価は未完了です（結果{len(all_rows)}行／想定{expected_n}行）。モデル読み込みエラーを上部ログで確認してください。')
        return 3

    pred_path = OUTPUT_DIR / 'benchmark_predictions.csv'
    write_csv(pred_path, all_rows)
    summary: dict[str, Any] = {
        'created_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'evaluation_data': data_source,
        'n_eval_cases': len(rows),
        'notice': '72件は合成会話データ。実際の通話性能の保証ではない。スコアは実確率として校正されていない。',
        'models': {'base_q4': str(BASE_Q4_PATH), 'trained_lora_q4': str(LORA_GGUF_PATH)},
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
        summary['conditions'][condition] = calculate_metrics(subset)
    # Recalculate prior Base/LoRA metrics if the earlier CSV is available.
    prior_lora = metrics_from_csv(PREVIOUS_RESULTS_CSV, 'lora_q4')
    prior_base = metrics_from_csv(PREVIOUS_RESULTS_CSV, 'base_q4')
    compare: dict[str, str] = {}
    if prior_lora:
        new = summary['conditions']['trained_lora_q4']
        old_c, new_c = prior_lora['complete'], new['complete']
        for metric, title in [('f1','F1'), ('recall','再現率'), ('precision','適合率')]:
            oldv, newv = old_c.get(metric), new_c.get(metric)
            if oldv is not None and newv is not None:
                compare[f'過去CSV LoRA Q4 {title}'] = pct(oldv)
                compare[f'今回LoRA Q4 {title}'] = pct(newv)
                compare[f'{title}差分（今回−過去）'] = f'{(newv-oldv)*100:+.1f}ポイント'
        if prior_lora.get('latency_sec', {}).get('mean') and new.get('latency_sec', {}).get('mean'):
            oldv, newv = prior_lora['latency_sec']['mean'], new['latency_sec']['mean']
            compare['過去CSV LoRA Q4 平均推論時間'] = f'{oldv:.2f}秒'
            compare['今回LoRA Q4 平均推論時間'] = f'{newv:.2f}秒'
        summary['previous_result_source'] = str(PREVIOUS_RESULTS_CSV)
        summary['previous_result_comparison_note'] = '以前のCSVが存在する場合の参考比較。生成条件が同一とは限らないため厳密なエポック間比較ではない。'
        summary['previous_result_comparison'] = compare
    summary_path = OUTPUT_DIR / 'benchmark_summary.json'
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    write_report(summary)
    # Rename partial file to completed marker; keep the full final CSV as the main output.
    try:
        (OUTPUT_DIR / 'predictions_partial.csv').unlink(missing_ok=True)
    except Exception:
        pass

    print('\n' + '=' * 68)
    print('評価完了。主な結果')
    print('=' * 68)
    for condition in ('base_q4', 'trained_lora_q4'):
        m = summary['conditions'][condition]
        c, p, q, l = m['complete'], m['partial'], m['output_quality'], m['latency_sec']
        print(f'\n【{condition}】')
        print(f"完了会話: 適合率{pct(c['precision'])} / 再現率{pct(c['recall'])} / F1 {pct(c['f1'])}")
        print(f"誤検知率{pct(c['false_positive_rate'])} / 見逃し率{pct(c['false_negative_rate'])}")
        print(f"途中会話の予測: {p['prediction_label_counts']}")
        print(f"出力形式不備{q['format_incomplete_count']}件 / 生成上限到達{q['finish_reason_length_count']}件 / 推論エラー{q['inference_error_count']}件")
        print(f"平均推論時間{l['mean']}秒 / P95 {l['p95']}秒")
    print('\n保存先（3ファイル）:')
    print(f'  ケースごとの全回答: {pred_path}')
    print(f'  指標・設定のJSON:  {summary_path}')
    print(f'  日本語レポート:     {OUTPUT_DIR / "evaluation_report.txt"}')
    print('注意：途中会話の正解ラベルは評価データの設計に依存します。72件は合成データです。')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\n中断されました。途中結果が predictions_partial.csv に保存されていれば利用できます。', file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f'\nエラー: {type(exc).__name__}: {exc}', file=sys.stderr)
        sys.exit(1)
