#!/usr/bin/env python3
"""Paired no-RAG vs RAG evaluation for a local llama.cpp Chat Completions endpoint.

Uses only Python standard library. Retrieval is local character n-gram TF-IDF cosine.
The KB documents must not contain test labels or verbatim held-out transcripts.
"""
from __future__ import annotations
import argparse, collections, csv, json, math, re, sys, time, unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

LABEL_KEYS=('label','gold_label','ground_truth','true_label','target_label','category','class','answer_label','expected_label','正解ラベル','ラベル')
TEXT_KEYS=('text','call_text','transcript','transcription','utterance','input_text','call','dialogue','content','prompt','input','conversation','電話内容','通話内容','本文','文字起こし','会話内容')

def norm_label(v:Any)->str|None:
    if v is None: return None
    if isinstance(v,bool): return 'fraud' if v else 'normal'
    if isinstance(v,(int,float)) and v in (0,1): return 'fraud' if v==1 else 'normal'
    s=re.sub(r'[\s_]+','-',str(v).strip().lower())
    if s in {'normal','non-fraud','nonfraud','legitimate','ham','safe','negative','正常','非詐欺','詐欺ではない','一般','一般通話'}: return 'normal'
    if s in {'fraud','scam','special-fraud','specialfraud','詐欺','特殊詐欺','positive','suspicious'}: return 'fraud'
    if any(x in s for x in ('non-fraud','nonfraud','非詐欺','詐欺ではない','正常')): return 'normal'
    if any(x in s for x in ('fraud','scam','特殊詐欺','詐欺')): return 'fraud'
    return None

def as_text(v:Any)->str|None:
    if isinstance(v,str) and v.strip(): return v.strip()
    if isinstance(v,list):
        p=[]
        for x in v:
            if isinstance(x,str) and x.strip(): p.append(x.strip())
            elif isinstance(x,dict):
                y=x.get('text') or x.get('content')
                if isinstance(y,str) and y.strip(): p.append(y.strip())
        return '\n'.join(p) if p else None
    if isinstance(v,dict):
        for k in ('text','content','transcript','value'):
            if k in v:
                x=as_text(v[k])
                if x: return x
    return None

def extract_text(r:dict, field:str|None):
    if field: return as_text(r.get(field)),field
    for k in TEXT_KEYS:
        if k in r:
            v=as_text(r[k])
            if v: return v,k
    return None,None

def extract_label(r:dict, field:str|None):
    if field: return norm_label(r.get(field)),field
    for k in LABEL_KEYS:
        if k in r:
            v=norm_label(r[k])
            if v: return v,k
    return None,None

def char_ngrams(text:str)->collections.Counter:
    s=unicodedata.normalize('NFKC',str(text)).lower()
    s=''.join(ch for ch in s if ch.isalnum() or ('\u3040'<=ch<='\u30ff') or ('\u3400'<=ch<='\u9fff'))
    out=collections.Counter()
    for n in (2,3,4):
        for i in range(max(0,len(s)-n+1)):
            out[f'{n}:{s[i:i+n]}']+=1
    return out

class LocalTfidfIndex:
    def __init__(self, docs:list[dict]):
        if not docs: raise ValueError('知識ベースが空です')
        self.docs=docs
        self.counts=[char_ngrams(d.get('retrieval_text','')) for d in docs]
        df=collections.Counter(t for c in self.counts for t in c)
        n=len(docs)
        self.idf={t:math.log((n+1)/(freq+1))+1.0 for t,freq in df.items()}
        self.vectors=[self._weight(c) for c in self.counts]
        self.norms=[math.sqrt(sum(v*v for v in x.values())) for x in self.vectors]
    def _weight(self,c):
        return {t:(1.0+math.log(freq))*self.idf[t] for t,freq in c.items() if t in self.idf}
    def search(self,query:str,k:int,min_score:float):
        q=self._weight(char_ngrams(query)); qn=math.sqrt(sum(v*v for v in q.values()))
        if not qn: return []
        scores=[]
        for i,vec in enumerate(self.vectors):
            dn=self.norms[i]
            if not dn: continue
            # Query-document cosine; small KB makes exact scoring inexpensive.
            dot=sum(v*vec.get(t,0.0) for t,v in q.items())
            score=dot/(qn*dn)
            if score>=min_score: scores.append((score,i))
        scores.sort(reverse=True)
        return [{'doc':self.docs[i],'score':score} for score,i in scores[:k]]

def parse_prediction(content:str)->str|None:
    s=(content or '').strip().lower()
    if s in {'fraud','normal'}: return s
    m=re.search(r'(?i)(?<![a-z])(fraud|normal)(?![a-z])',s)
    return m.group(1).lower() if m else None

def metrics(rows:list[dict],key:str):
    tp=sum(x['gold']=='fraud' and x[key]['prediction']=='fraud' for x in rows)
    fp=sum(x['gold']=='normal' and x[key]['prediction']=='fraud' for x in rows)
    fn=sum(x['gold']=='fraud' and x[key]['prediction']!='fraud' for x in rows)
    tn=sum(x['gold']=='normal' and x[key]['prediction']=='normal' for x in rows)
    unknown=sum(x[key]['prediction'] is None for x in rows)
    n=len(rows); correct=sum(x['gold']==x[key]['prediction'] for x in rows)
    p=tp/(tp+fp) if tp+fp else 0.0
    r=tp/(tp+fn) if tp+fn else 0.0
    f=2*p*r/(p+r) if p+r else 0.0
    return {'total':n,'correct':correct,'TP':tp,'FP':fp,'FN':fn,'TN':tn,'unknown':unknown,
            'accuracy':correct/n if n else 0.0,'precision_fraud':p,'recall_fraud':r,'f1_fraud':f}

def call_api(url:str,model:str,system_text:str,user_text:str,max_tokens:int,timeout:int):
    payload={'model':model,'messages':[{'role':'system','content':system_text},{'role':'user','content':user_text}],
        'temperature':0,'top_p':1.0,'max_tokens':max_tokens,'stream':False,
        'chat_template_kwargs':{'enable_thinking':False}}
    req=Request(url,data=json.dumps(payload,ensure_ascii=False).encode('utf-8'),
                headers={'Content-Type':'application/json'},method='POST')
    with urlopen(req,timeout=timeout) as resp: result=json.loads(resp.read().decode('utf-8'))
    choices=result.get('choices') or []
    if not choices: raise ValueError('API response has no choices')
    ch=choices[0]; msg=ch.get('message') or {}
    content=msg.get('content') or ''
    usage=result.get('usage') or {}
    return {'prediction':parse_prediction(str(content)),'content':str(content),
      'finish_reason':ch.get('finish_reason'),'completion_tokens':usage.get('completion_tokens'),
      'prompt_tokens':usage.get('prompt_tokens'),'total_tokens':usage.get('total_tokens'),
      'error':None}

SYSTEM_TEXT=(
 'あなたは日本語の通話内容を二値分類する判定器です。'
 '通話本文に実際に書かれている発言・行動を主な根拠として、特殊詐欺の疑いがある場合は fraud、疑いがない場合は normal と判断します。'
 '参考情報が提示された場合、それは過去の参考事例であり、現在の通話の事実や正解ラベルではありません。'
 '参考情報と似た単語や肩書きがあるだけで fraud と判定せず、現在の通話に具体的な要求や誘導が現れているかを確認してください。'
 '参考情報が現在の通話と関係しない場合は無視してください。'
 '通話本文にない事実を補わないでください。回答は fraud または normal の1語だけにしてください。'
)

def build_rag_user(call_text:str, hits:list[dict])->str:
    if not hits: return '【判定対象の通話】\n'+call_text
    parts=['【参考情報：過去事例から整理した補助知識】',
      '以下は類似事例の要約です。現在の通話と同一の事実とは限りません。現在の通話内の発言・行動と一致する点があるかだけを確認してください。']
    for i,h in enumerate(hits,1):
        d=h['doc']
        parts.append(f"[参考{i} / {d.get('id')} / 類似度={h['score']:.3f}]\n{d['retrieval_text']}")
    parts.append('【判定対象の通話】\n'+call_text)
    return '\n\n'.join(parts)

def main():
    ap=argparse.ArgumentParser(description='同一プロンプトでRAGなし/ありを対比較評価')
    ap.add_argument('--data',default='/home/tokusagi/tokushusagi/test_mixed_eval.jsonl')
    ap.add_argument('--knowledge-base',default='/home/tokusagi/tokushusagi/model/rag_knowledge_base.jsonl')
    ap.add_argument('--url',default='http://127.0.0.1:18082/v1/chat/completions')
    ap.add_argument('--model',default='Qwen3.5-4B-ZenSagi-Q6_K')
    ap.add_argument('--mode',choices=['both','rag','no-rag'],default='both')
    ap.add_argument('--top-k',type=int,default=3)
    ap.add_argument('--min-score',type=float,default=0.12)
    ap.add_argument('--max-tokens',type=int,default=8)
    ap.add_argument('--timeout',type=int,default=300)
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--output-dir',default='/home/tokusagi/tokushusagi/results/eval_q6k_rag')
    ap.add_argument('--save-transcripts',action='store_true',help='JSONLに通話全文を保存。初期値では保存しない')
    a=ap.parse_args()
    dp=Path(a.data); kp=Path(a.knowledge_base)
    if not dp.is_file(): print(f'[ERROR] 評価データがありません: {dp}',file=sys.stderr); return 2
    if a.mode in ('both','rag') and not kp.is_file(): print(f'[ERROR] RAG知識ベースがありません: {kp}',file=sys.stderr); return 2
    records=[]
    try:
        for no,line in enumerate(dp.read_text(encoding='utf-8-sig').splitlines(),1):
            if line.strip():
                o=json.loads(line)
                text=as_text(o.get('conversation'))
                label=norm_label(o.get('gold_label'))
                if not text or not label: raise ValueError(f'{no}行目: conversation/gold_labelを読み取れません')
                records.append({'line':no,'text':text,'gold':label,'id':o.get('id'),'source_id':o.get('source_id')})
    except Exception as e: print(f'[ERROR] 評価データ読込: {e}',file=sys.stderr); return 2
    if a.limit>0: records=records[:a.limit]
    if not records: print('[ERROR] 評価データが0件です',file=sys.stderr); return 2
    docs=[]; index=None
    if a.mode in ('both','rag'):
        try:
            for line in kp.read_text(encoding='utf-8-sig').splitlines():
                if line.strip(): docs.append(json.loads(line))
            if not docs: raise ValueError('知識ベースに文書がありません')
            for d in docs:
                if not d.get('retrieval_text'): raise ValueError(f"retrieval_textがありません: {d.get('id')}")
            index=LocalTfidfIndex(docs)
        except Exception as e: print(f'[ERROR] RAG知識ベース読込: {e}',file=sys.stderr); return 2
    print(f'評価データ: {dp} ({len(records)}件)')
    print(f'モード: {a.mode}; API: {a.url}; thinking=False; max_tokens={a.max_tokens}')
    if index:
        print(f'RAG知識: {kp} ({len(docs)}文書); top_k={a.top_k}; min_score={a.min_score}')
    outdir=Path(a.output_dir); outdir.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    jsonl=outdir/f'predictions_{stamp}.jsonl'; csvp=outdir/f'predictions_{stamp}.csv'; sump=outdir/f'summary_{stamp}.json'
    rows=[]; start=time.time(); retrieval_counts=collections.Counter(); coverage=0; score_list=[]; overlap_excluded=0
    for i,r in enumerate(records,1):
        hits=index.search(r['text'],a.top_k,a.min_score) if index else []
        # Exclude any KB document sharing an explicit id/source_id with this held-out case.
        heldout_ids={str(v) for v in (r.get('id'),r.get('source_id')) if v not in (None,'')}
        filtered=[]
        for h in hits:
            doc_ids={str(v) for v in (h['doc'].get('id'),h['doc'].get('source_id')) if v not in (None,'')}
            if heldout_ids & doc_ids:
                overlap_excluded += 1
            else:
                filtered.append(h)
        hits=filtered
        if hits: coverage+=1
        for h in hits:
            retrieval_counts[h['doc']['id']]+=1; score_list.append(h['score'])
        row={'line':r['line'],'id':r['id'],'gold':r['gold'],
             'retrieved_docs':[{'id':h['doc']['id'],'score':round(h['score'],6),'category':h['doc'].get('category')} for h in hits]}
        variants=[]
        if a.mode in ('both','no-rag'): variants.append(('no_rag','【判定対象の通話】\n'+r['text']))
        if a.mode in ('both','rag'): variants.append(('rag',build_rag_user(r['text'],hits)))
        for variant,user_text in variants:
            try:
                row[variant]=call_api(a.url,a.model,SYSTEM_TEXT,user_text,a.max_tokens,a.timeout)
            except (HTTPError,URLError,TimeoutError,json.JSONDecodeError,OSError,ValueError) as e:
                row[variant]={'prediction':None,'content':'','finish_reason':None,
                    'completion_tokens':None,'prompt_tokens':None,'total_tokens':None,
                    'error':f'{type(e).__name__}: {e}'}
                print(f"[{i:03d}/{len(records):03d}] {variant} API ERROR: {row[variant]['error']}",file=sys.stderr)
        if a.save_transcripts: row['conversation']=r['text']
        rows.append(row)
        n= row.get('no_rag',{}).get('prediction','-')
        g= row.get('rag',{}).get('prediction','-')
        print(f"[{i:03d}/{len(records):03d}] gold={r['gold']:6s} no-RAG={str(n):6s} RAG={str(g):6s} retrieved={len(hits)}")
    summary={'data':str(dp),'knowledge_base':str(kp) if index else None,'model':a.model,'mode':a.mode,
      'retrieval':{'method':'character n-gram TF-IDF cosine (2-4 grams)','top_k':a.top_k,'min_score':a.min_score,
        'docs_total':len(docs),'cases_with_context':coverage,'coverage':coverage/len(records),
        'mean_retrieved_score':sum(score_list)/len(score_list) if score_list else 0.0,
        'document_retrieval_counts':dict(retrieval_counts),'overlap_docs_excluded':overlap_excluded},'max_tokens':a.max_tokens,
      'elapsed_seconds':time.time()-start,'cases':len(records)}
    if a.mode in ('both','no-rag'): summary['no_rag_metrics']=metrics(rows,'no_rag')
    if a.mode in ('both','rag'): summary['rag_metrics']=metrics(rows,'rag')
    if a.mode=='both':
        summary['delta_rag_minus_no_rag']={k:summary['rag_metrics'][k]-summary['no_rag_metrics'][k]
           for k in ('accuracy','precision_fraud','recall_fraud','f1_fraud')}
        summary['paired_changed_predictions']=sum(x['no_rag']['prediction']!=x['rag']['prediction'] for x in rows)
    jsonl.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf-8')
    flat=[]
    for x in rows:
        z={'line':x['line'],'id':x.get('id'),'gold':x['gold'],
           'retrieved_ids':';'.join(d['id'] for d in x.get('retrieved_docs',[])),
           'retrieved_scores':';'.join(str(d['score']) for d in x.get('retrieved_docs',[]))}
        for variant in ('no_rag','rag'):
            if variant in x:
                for key in ('prediction','finish_reason','completion_tokens','prompt_tokens','total_tokens','content','error'):
                    z[f'{variant}_{key}']=x[variant].get(key)
        flat.append(z)
    fields=sorted({k for x in flat for k in x})
    with csvp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(flat)
    sump.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n===== 評価結果 =====')
    for variant in ('no_rag','rag'):
        m=summary.get(f'{variant}_metrics')
        if m:
            print(f"[{variant}] Accuracy={m['accuracy']:.4f} Precision={m['precision_fraud']:.4f} Recall={m['recall_fraud']:.4f} F1={m['f1_fraud']:.4f}")
            print(f" TP={m['TP']} FP={m['FP']} FN={m['FN']} TN={m['TN']} unknown={m['unknown']}")
    if a.mode=='both': print('RAG - no-RAG:',summary['delta_rag_minus_no_rag'])
    print(f"RAG適用率: {coverage}/{len(records)} ({coverage/len(records):.1%})")
    print(f'経過時間: {summary["elapsed_seconds"]:.1f}秒')
    print('詳細JSONL:',jsonl); print('詳細CSV:',csvp); print('集計JSON:',sump)
    return 0
if __name__=='__main__': raise SystemExit(main())
