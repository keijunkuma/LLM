#!/usr/bin/env python3
# ============================================================
# Qwen3 4BベースモデルのQLoRAファインチューニング（詐欺判定用）
# ============================================================
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset

# ============================================================
# 1. モデル・トークナイザー読み込み
# ============================================================
MODEL_PATH = "/home/tokusagi/tokushusagi/model/qwen34B"

print("=" * 60)
print("Qwen3 4BベースモデルのQLoRAファインチューニング")
print("=" * 60)

print("\n[1/6] トークナイザーを読み込み中...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token  # パディングトークン設定

print("[2/6] モデルを4bit量子化（QLoRA）して読み込み中...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,           # 4bit量子化
    bnb_4bit_quant_type="nf4",   # NormalFloat4
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,  # 2段階量子化で精度保持
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,
    device_map="cuda",
    torch_dtype=torch.float16,
)

print(f"  ✓ GPU VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB")

# ============================================================
# 2. LoRA設定
# ============================================================
print("\n[3/6] LoRA設定を適用中...")
peft_config = LoraConfig(
    r=32,                    # LoRA rank
    lora_alpha=64,           # alpha = 2 * r
    lora_dropout=0.1,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",      # Attention
        "gate_proj", "up_proj", "down_proj",          # FFN
    ],
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

# ============================================================
# 3. データセット読み込み（チャットフォーマット変換）
# ============================================================
print("\n[4/6] データセットを読み込み中...")

def apply_chat_template(examples):
    """メッセージリストをチャットテンプレートに変換"""
    texts = []
    for messages in examples["messages"]:
        text = tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=False
        )
        texts.append(text)
    return {"text": texts}

dataset = load_dataset("json", data_files="/home/tokusagi/tokushusagi/LLMqwen8/train.jsonl")
dataset = dataset.map(apply_chat_template, batched=True)
dataset = dataset["train"].train_test_split(test_size=0.1)  # 10%をバリデーション用

print(f"  トレーン: {len(dataset['train'])}件")
print(f"  バリデーション: {len(dataset['test'])}件")

# ============================================================
# 4. 学習設定
# ============================================================
print("\n[5/6] 学習設定を適用中...")
training_args = SFTConfig(
    output_dir="./scam_lora",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,     # 実質バッチサイズ = 2 * 4 = 8
    learning_rate=2e-4,
    bf16=True,                         # A100/4090向け高速モード
    logging_steps=10,
    save_steps=50,
    save_strategy="steps",
    save_total_limit=3,
    eval_strategy="steps",
    eval_steps=50,
    fp16=False,
    dataloader_num_workers=4,
    max_length=2048,
    warmup_ratio=0.05,
    weight_decay=0.01,
)

# ============================================================
# 5. 学習実行
# ============================================================
print("\n[6/6] 学習開始！")
print("=" * 60)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    processing_class=tokenizer,
    args=training_args,
)

trainer.train()

# ============================================================
# 6. 保存
# ============================================================
trainer.save_model("./scam_lora")
print("\n" + "=" * 60)
print("学習完了！LoRAアダプタを './scam_lora' に保存しました")
print("=" * 60)
