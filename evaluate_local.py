
import argparse
import json
import re
import time
from pathlib import Path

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


SYSTEM_PROMPT = """あなたは電話会話の特殊詐欺判定モデルです。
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
        {"role": "system", "content": SYSTEM_PROMPT},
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
        f"{SYSTEM_PROMPT}\n\n"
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


def load_model(model_path, adapter_path=None):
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
    model, tokenizer = load_model(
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0)

    args = parser.parse_args()
    evaluate(args)
