#!/usr/bin/env python3
"""Paired no-RAG vs Embedding-RAG evaluation using the legacy prompt/API settings.

- Keeps the legacy SYSTEM_TEXT, user prompt layout, API payload, and parser.
- Replaces only character n-gram TF-IDF retrieval with multilingual-E5 embeddings.
- Uses query: prefix for queries and passage: prefix for KB documents.
- Does not modify the original evaluator or knowledge base.

Dependencies for RAG mode:
    pip install -U sentence-transformers
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


def norm_label(v: Any) -> str | None:
    if v is None:
        return None
    if isinstance(v, bool):
        return 'fraud' if v else 'normal'
    if isinstance(v, (int, float)) and v in (0, 1):
        return 'fraud' if v == 1 else 'normal'
    s = re.sub(r'[\s_]+', '-', str(v).strip().lower())
    if s in {
        'normal', 'non-fraud', 'nonfraud', 'legitimate', 'ham', 'safe',
        'negative', '正常', '非詐欺', '詐欺ではない', '一般', '一般通話'
    }:
        return 'normal'
    if s in {
        'fraud', 'scam', 'special-fraud', 'specialfraud', '詐欺',
        '特殊詐欺', 'positive', 'suspicious'
    }:
        return 'fraud'
    if any(x in s for x in ('non-fraud', 'nonfraud', '非詐欺', '詐欺ではない', '正常')):
        return 'normal'
    if any(x in s for x in ('fraud', 'scam', '特殊詐欺', '詐欺')):
        return 'fraud'
    return None


def as_text(v: Any) -> str | None:
    if isinstance(v, str) and v.strip():
        return v.strip()
    if isinstance(v, list):
        parts = []
        for x in v:
            if isinstance(x, str) and x.strip():
                parts.append(x.strip())
            elif isinstance(x, dict):
                y = x.get('text') or x.get('content')
                if isinstance(y, str) and y.strip():
                    parts.append(y.strip())
        return '\n'.join(parts) if parts else None
    if isinstance(v, dict):
        for key in ('text', 'content', 'transcript', 'value'):
            if key in v:
                result = as_text(v[key])
                if result:
                    return result
    return None


def parse_prediction(content: str) -> str | None:
    """Legacy parser: exact label first, otherwise the first standalone label."""
    s = (content or '').strip().lower()
    if s in {'fraud', 'normal'}:
        return s
    match = re.search(r'(?i)(?<![a-z])(fraud|normal)(?![a-z])', s)
    return match.group(1).lower() if match else None


def metrics(rows: list[dict], key: str) -> dict:
    tp = sum(x['gold'] == 'fraud' and x[key]['prediction'] == 'fraud' for x in rows)
    fp = sum(x['gold'] == 'normal' and x[key]['prediction'] == 'fraud' for x in rows)
    fn = sum(x['gold'] == 'fraud' and x[key]['prediction'] != 'fraud' for x in rows)
    tn = sum(x['gold'] == 'normal' and x[key]['prediction'] == 'normal' for x in rows)
    unknown = sum(x[key]['prediction'] is None for x in rows)
    n = len(rows)
    correct = sum(x['gold'] == x[key]['prediction'] for x in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        'total': n,
        'correct': correct,
        'TP': tp,
        'FP': fp,
        'FN': fn,
        'TN': tn,
        'unknown': unknown,
        'accuracy': correct / n if n else 0.0,
        'precision_fraud': precision,
        'recall_fraud': recall,
        'f1_fraud': f1,
    }


def call_api(
    url: str,
    model: str,
    system_text: str,
    user_text: str,
    max_tokens: int,
    timeout: int,
) -> dict:
    """Legacy Chat Completions request settings."""
    payload = {
        'model': model,
        'messages': [
            {'role': 'system', 'content': system_text},
            {'role': 'user', 'content': user_text},
        ],
        'temperature': 0,
        'top_p': 1.0,
        'max_tokens': max_tokens,
        'stream': False,
        'chat_template_kwargs': {'enable_thinking': False},
    }
    req = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    with urlopen(req, timeout=timeout) as response:
        result = json.loads(response.read().decode('utf-8'))

    choices = result.get('choices') or []
    if not choices:
        raise ValueError('API response has no choices')
    choice = choices[0]
    message = choice.get('message') or {}
    content = message.get('content') or ''
    usage = result.get('usage') or {}
    return {
        'prediction': parse_prediction(str(content)),
        'content': str(content),
        'finish_reason': choice.get('finish_reason'),
        'completion_tokens': usage.get('completion_tokens'),
        'prompt_tokens': usage.get('prompt_tokens'),
        'total_tokens': usage.get('total_tokens'),
        'error': None,
    }


# Exact legacy system prompt. Do not edit when comparing against the old evaluator.
SYSTEM_TEXT = (
    'あなたは日本語の通話内容を二値分類する判定器です。'
    '通話本文に実際に書かれている発言・行動を主な根拠として、特殊詐欺の疑いがある場合は fraud、疑いがない場合は normal と判断します。'
    '参考情報が提示された場合、それは過去の参考事例であり、現在の通話の事実や正解ラベルではありません。'
    '参考情報と似た単語や肩書きがあるだけで fraud と判定せず、現在の通話に具体的な要求や誘導が現れているかを確認してください。'
    '参考情報が現在の通話と関係しない場合は無視してください。'
    '通話本文にない事実を補わないでください。回答は fraud または normal の1語だけにしてください。'
)


def build_rag_user(call_text: str, hits: list[dict]) -> str:
    """Exact legacy RAG user-prompt layout."""
    if not hits:
        return '【判定対象の通話】\n' + call_text
    parts = [
        '【参考情報：過去事例から整理した補助知識】',
        '以下は類似事例の要約です。現在の通話と同一の事実とは限りません。現在の通話内の発言・行動と一致する点があるかだけを確認してください。',
    ]
    for i, hit in enumerate(hits, 1):
        doc = hit['doc']
        parts.append(
            f"[参考{i} / {doc.get('id')} / 類似度={hit['score']:.3f}]\n"
            f"{doc['retrieval_text']}"
        )
    parts.append('【判定対象の通話】\n' + call_text)
    return '\n\n'.join(parts)


class LocalEmbeddingIndex:
    """Local cosine-similarity index using sentence-transformers multilingual-E5."""

    def __init__(self, docs: list[dict], model_name: str, device: str = 'cpu'):
        if not docs:
            raise ValueError('知識ベースが空です')
        try:
            from sentence_transformers import SentenceTransformer
            import numpy as np
        except ImportError as exc:
            raise RuntimeError(
                'Embedding RAGには sentence-transformers が必要です。'
                ' `pip install -U sentence-transformers` を実行してください。'
            ) from exc

        self.np = np
        self.docs = docs
        for doc in docs:
            if not isinstance(doc.get('retrieval_text'), str) or not doc['retrieval_text'].strip():
                raise ValueError(f"retrieval_textがありません: {doc.get('id')}")

        print(f'[Embedding] モデル読み込み: {model_name} (device={device})', flush=True)
        self.model = SentenceTransformer(model_name, device=device)

        # E5 convention: documents use "passage: ", queries use "query: ".
        passages = ['passage: ' + doc['retrieval_text'] for doc in docs]
        print(f'[Embedding] 知識ベース {len(passages)}文書をベクトル化中...', flush=True)
        self.doc_vectors = self.model.encode(
            passages,
            batch_size=16,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        self.doc_vectors = np.asarray(self.doc_vectors, dtype=np.float32)

    def search(self, query: str, k: int, min_score: float) -> list[dict]:
        if k <= 0:
            return []
        query_vector = self.model.encode(
            'query: ' + query,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        query_vector = self.np.asarray(query_vector, dtype=self.np.float32).reshape(-1)
        scores = self.doc_vectors @ query_vector
        order = self.np.argsort(scores)[::-1]

        hits = []
        for idx in order:
            score = float(scores[int(idx)])
            if score < min_score:
                continue
            hits.append({'doc': self.docs[int(idx)], 'score': score})
            if len(hits) >= k:
                break
        return hits


def load_eval_records(path: Path, limit: int = 0) -> list[dict]:
    records = []
    for line_no, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        # Matches the evaluation JSONL format used in the old evaluator.
        text = as_text(obj.get('conversation'))
        label = norm_label(obj.get('gold_label'))
        if not text or not label:
            raise ValueError(f'{line_no}行目: conversation/gold_labelを読み取れません')
        records.append({
            'line': line_no,
            'text': text,
            'gold': label,
            'id': obj.get('id'),
            'source_id': obj.get('source_id'),
        })
        if limit > 0 and len(records) >= limit:
            break
    return records


def main() -> int:
    ap = argparse.ArgumentParser(
        description='旧版と同じ判定プロンプト/API設定で、Embedding RAGあり/なしを対比較評価'
    )
    ap.add_argument('--input', '--data', dest='input',
                    default='/home/tokusagi/tokushusagi/test_mixed_eval.jsonl')
    ap.add_argument('--knowledge-base',
                    default='/home/tokusagi/tokushusagi/rag/rag_knowledge_base.jsonl')
    ap.add_argument('--url', default='http://127.0.0.1:18082/v1/chat/completions')
    ap.add_argument('--model', default='Qwen3.5-4B-ZenSagi-Q6_K')
    ap.add_argument('--mode', choices=['both', 'rag', 'no-rag'], default='both')
    ap.add_argument('--embedding-model', default='intfloat/multilingual-e5-base')
    ap.add_argument('--device', default='cpu', help='Embeddingモデルの実行デバイス (default: cpu)')
    ap.add_argument('--top-k', type=int, default=3)
    ap.add_argument('--min-score', type=float, default=0.50)
    ap.add_argument('--max-tokens', type=int, default=8)
    ap.add_argument('--timeout', type=int, default=300)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--output-dir', default='/home/tokusagi/tokushusagi/rag/results/eval_legacy_prompt_embedding')
    ap.add_argument('--save-transcripts', action='store_true',
                    help='JSONLに通話全文を保存。初期値では保存しない')
    args = ap.parse_args()

    data_path = Path(args.input)
    kb_path = Path(args.knowledge_base)
    if not data_path.is_file():
        print(f'[ERROR] 評価データがありません: {data_path}', file=sys.stderr)
        return 2
    if args.mode in ('both', 'rag') and not kb_path.is_file():
        print(f'[ERROR] RAG知識ベースがありません: {kb_path}', file=sys.stderr)
        return 2

    try:
        records = load_eval_records(data_path, args.limit)
        if not records:
            raise ValueError('評価データが0件です')
    except Exception as exc:
        print(f'[ERROR] 評価データ読込: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2

    docs: list[dict] = []
    index = None
    if args.mode in ('both', 'rag'):
        try:
            for line in kb_path.read_text(encoding='utf-8-sig').splitlines():
                if line.strip():
                    docs.append(json.loads(line))
            if not docs:
                raise ValueError('知識ベースに文書がありません')
            index = LocalEmbeddingIndex(docs, args.embedding_model, args.device)
        except Exception as exc:
            print(f'[ERROR] Embedding RAG初期化: {type(exc).__name__}: {exc}', file=sys.stderr)
            return 2

    print(f'評価データ: {data_path} ({len(records)}件)')
    print(f'モード: {args.mode}; API: {args.url}; model={args.model}')
    print('判定条件: legacy SYSTEM_TEXT / legacy user prompt / temperature=0 / top_p=1.0 / thinking=False')
    if index:
        print(
            f'RAG知識: {kb_path} ({len(docs)}文書); '
            f'embedding={args.embedding_model}; device={args.device}; '
            f'top_k={args.top_k}; min_score={args.min_score}'
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    jsonl_path = out_dir / f'predictions_{stamp}.jsonl'
    csv_path = out_dir / f'predictions_{stamp}.csv'
    summary_path = out_dir / f'summary_{stamp}.json'

    rows = []
    start = time.time()
    retrieval_counts = collections.Counter()
    coverage = 0
    score_list = []
    overlap_excluded = 0

    for i, record in enumerate(records, 1):
        hits = index.search(record['text'], args.top_k, args.min_score) if index else []

        # Exclude a KB document sharing an explicit id/source_id with this held-out case.
        heldout_ids = {
            str(value) for value in (record.get('id'), record.get('source_id'))
            if value not in (None, '')
        }
        filtered_hits = []
        for hit in hits:
            doc_ids = {
                str(value) for value in (hit['doc'].get('id'), hit['doc'].get('source_id'))
                if value not in (None, '')
            }
            if heldout_ids & doc_ids:
                overlap_excluded += 1
            else:
                filtered_hits.append(hit)
        hits = filtered_hits

        if hits:
            coverage += 1
        for hit in hits:
            retrieval_counts[str(hit['doc'].get('id', 'unknown'))] += 1
            score_list.append(hit['score'])

        row = {
            'line': record['line'],
            'id': record['id'],
            'gold': record['gold'],
            'retrieved_docs': [
                {
                    'id': hit['doc'].get('id'),
                    'score': round(hit['score'], 6),
                    'category': hit['doc'].get('category'),
                }
                for hit in hits
            ],
        }

        variants = []
        if args.mode in ('both', 'no-rag'):
            # Exact legacy no-RAG user prompt.
            variants.append(('no_rag', '【判定対象の通話】\n' + record['text']))
        if args.mode in ('both', 'rag'):
            # Exact legacy RAG prompt construction, with embedding-retrieved documents.
            variants.append(('rag', build_rag_user(record['text'], hits)))

        for variant, user_text in variants:
            try:
                row[variant] = call_api(
                    args.url, args.model, SYSTEM_TEXT, user_text,
                    args.max_tokens, args.timeout,
                )
            except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, OSError, ValueError) as exc:
                row[variant] = {
                    'prediction': None,
                    'content': '',
                    'finish_reason': None,
                    'completion_tokens': None,
                    'prompt_tokens': None,
                    'total_tokens': None,
                    'error': f'{type(exc).__name__}: {exc}',
                }
                print(
                    f"[{i:03d}/{len(records):03d}] {variant} API ERROR: {row[variant]['error']}",
                    file=sys.stderr,
                )

        if args.save_transcripts:
            row['conversation'] = record['text']
        rows.append(row)

        no_rag_prediction = row.get('no_rag', {}).get('prediction', '-')
        rag_prediction = row.get('rag', {}).get('prediction', '-')
        print(
            f"[{i:03d}/{len(records):03d}] gold={record['gold']:6s} "
            f"no-RAG={str(no_rag_prediction):6s} RAG={str(rag_prediction):6s} "
            f"retrieved={len(hits)}",
            flush=True,
        )

    elapsed = time.time() - start
    summary = {
        'data': str(data_path),
        'knowledge_base': str(kb_path) if index else None,
        'model': args.model,
        'mode': args.mode,
        'prompt_api_condition': {
            'system_prompt': 'legacy SYSTEM_TEXT (same as evaluate_q6k_rag.py)',
            'user_prompt': 'legacy no-RAG/RAG prompt layout',
            'temperature': 0,
            'top_p': 1.0,
            'max_tokens': args.max_tokens,
            'thinking': False,
            'parser': 'legacy first standalone fraud/normal match',
        },
        'retrieval': {
            'method': 'multilingual-E5 embedding cosine similarity',
            'embedding_model': args.embedding_model,
            'device': args.device,
            'document_prefix': 'passage: ',
            'query_prefix': 'query: ',
            'top_k': args.top_k,
            'min_score': args.min_score,
            'docs_total': len(docs),
            'cases_with_context': coverage,
            'coverage': coverage / len(records),
            'mean_retrieved_score': sum(score_list) / len(score_list) if score_list else 0.0,
            'document_retrieval_counts': dict(retrieval_counts),
            'overlap_docs_excluded': overlap_excluded,
        },
        'elapsed_seconds': elapsed,
        'cases': len(records),
    }

    if args.mode in ('both', 'no-rag'):
        summary['no_rag_metrics'] = metrics(rows, 'no_rag')
    if args.mode in ('both', 'rag'):
        summary['rag_metrics'] = metrics(rows, 'rag')
    if args.mode == 'both':
        summary['delta_rag_minus_no_rag'] = {
            key: summary['rag_metrics'][key] - summary['no_rag_metrics'][key]
            for key in ('accuracy', 'precision_fraud', 'recall_fraud', 'f1_fraud')
        }
        summary['paired_changed_predictions'] = sum(
            x['no_rag']['prediction'] != x['rag']['prediction'] for x in rows
        )

    jsonl_path.write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows),
        encoding='utf-8',
    )

    flat_rows = []
    for row in rows:
        flat = {
            'line': row['line'],
            'id': row.get('id'),
            'gold': row['gold'],
            'retrieved_ids': ';'.join(
                str(doc['id']) for doc in row.get('retrieved_docs', []) if doc.get('id') is not None
            ),
            'retrieved_scores': ';'.join(
                str(doc['score']) for doc in row.get('retrieved_docs', [])
            ),
        }
        for variant in ('no_rag', 'rag'):
            if variant in row:
                for key in (
                    'prediction', 'finish_reason', 'completion_tokens', 'prompt_tokens',
                    'total_tokens', 'content', 'error'
                ):
                    flat[f'{variant}_{key}'] = row[variant].get(key)
        flat_rows.append(flat)

    fields = sorted({key for row in flat_rows for key in row})
    with csv_path.open('w', encoding='utf-8-sig', newline='') as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat_rows)

    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

    print('\n===== 評価結果 =====')
    for variant in ('no_rag', 'rag'):
        result = summary.get(f'{variant}_metrics')
        if result:
            print(
                f"[{variant}] Accuracy={result['accuracy']:.4f} "
                f"Precision={result['precision_fraud']:.4f} "
                f"Recall={result['recall_fraud']:.4f} F1={result['f1_fraud']:.4f}"
            )
            print(
                f" TP={result['TP']} FP={result['FP']} FN={result['FN']} "
                f"TN={result['TN']} unknown={result['unknown']}"
            )
    if args.mode == 'both':
        print('RAG - no-RAG:', summary['delta_rag_minus_no_rag'])
        print('予測が変化した件数:', summary['paired_changed_predictions'])
    print(f'RAG適用率: {coverage}/{len(records)} ({coverage / len(records):.1%})')
    print(f'経過時間: {elapsed:.1f}秒')
    print('詳細JSONL:', jsonl_path)
    print('詳細CSV:', csv_path)
    print('集計JSON:', summary_path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
