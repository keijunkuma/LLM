#!/usr/bin/env python3
"""Test selected JSONL rows through llama.cpp Chat Completions with Qwen3.5 thinking disabled."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

DATA = Path('/home/tokusagi/tokushusagi/test_mixed_eval.jsonl')
URL = 'http://127.0.0.1:18082/v1/chat/completions'
TARGET_LINES = (20, 91, 97)  # 1-based source JSONL line numbers


def as_text(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        chunks = []
        for item in value:
            if isinstance(item, str) and item.strip():
                chunks.append(item.strip())
            elif isinstance(item, dict):
                part = item.get('text') or item.get('content')
                if isinstance(part, str) and part.strip():
                    chunks.append(part.strip())
        return '\n'.join(chunks)
    if isinstance(value, dict):
        for key in ('text', 'content', 'transcript', 'value'):
            if key in value:
                result = as_text(value[key])
                if result:
                    return result
    return ''


def main() -> int:
    if not DATA.is_file():
        print(f'[ERROR] JSONL not found: {DATA}', file=sys.stderr)
        return 2

    wanted = set(TARGET_LINES)
    found = {}
    with DATA.open(encoding='utf-8') as f:
        for line_no, raw in enumerate(f, 1):
            if line_no not in wanted or not raw.strip():
                continue
            record = json.loads(raw)
            text = as_text(record.get('conversation'))
            if not text:
                print(f'[ERROR] line {line_no}: conversation field is empty or unsupported', file=sys.stderr)
                return 2
            found[line_no] = (text, record.get('gold_label'))

    missing = sorted(wanted - found.keys())
    if missing:
        print(f'[ERROR] source line(s) not found: {missing}', file=sys.stderr)
        return 2

    system_text = (
        'あなたは通話内容を二値分類する判定器です。'
        '通話本文に書かれた情報だけを根拠に、特殊詐欺の疑いがあれば fraud、'
        '疑いがなければ normal と判定してください。'
        '出力は fraud または normal の1語だけにしてください。'
        '説明、思考過程、タグは出力しないでください。'
    )

    for line_no in TARGET_LINES:
        conversation, gold = found[line_no]
        payload = {
            'model': 'Qwen3.5-4B-ZenSagi',
            'messages': [
                {'role': 'system', 'content': system_text},
                {'role': 'user', 'content': '通話内容:\n' + conversation},
            ],
            'temperature': 0,
            'top_p': 1.0,
            'max_tokens': 32,
            'stream': False,
            'chat_template_kwargs': {'enable_thinking': False},
        }
        request = Request(
            URL,
            data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        print('=' * 64)
        print(f'JSONL行: {line_no} | gold_label: {gold}')
        try:
            with urlopen(request, timeout=300) as response:
                result = json.loads(response.read().decode('utf-8'))
            choice = (result.get('choices') or [{}])[0]
            message = choice.get('message') or {}
            print('finish_reason:', choice.get('finish_reason'))
            print('model output:', repr(message.get('content', '')))
            reasoning = message.get('reasoning_content')
            if reasoning:
                print('reasoning_content:', repr(reasoning))
            usage = result.get('usage') or {}
            if usage:
                print('usage:', usage)
        except HTTPError as exc:
            body = exc.read().decode('utf-8', errors='replace')
            print(f'[HTTP ERROR] {exc.code}: {body[:2000]}')
        except (URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            print(f'[ERROR] {type(exc).__name__}: {exc}')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
