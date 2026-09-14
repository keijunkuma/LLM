#!/usr/bin/env python3
"""
QLoRAアダプタをベースモデルにマージしてGGUF形式で保存
ステップ1: LoRAマージ
ステップ2: GGUF変換
"""
import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM
import argparse
import os
import subprocess
import sys

def merge_lora(lora_path, base_model_path):
    """LoRAアダプタをベースモデルにマージ"""
    print(f"ベースモデルを読み込み中: {base_model_path}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    
    print(f"LoRAアダプタを読み込み中: {lora_path}")
    model = PeftModel.from_pretrained(model, lora_path)
    
    print(f"LoRAをマージ中...")
    model = model.merge_and_unload()
    
    output_path = f"{base_model_path}-lora-merged"
    print(f"マージ済みモデルを保存中: {output_path}")
    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)
    
    return output_path

def convert_to_gguf(merged_model_path, output_path, output_type):
    """マージ済みモデルをGGUFに変換"""
    print(f"GGUFに変換中: {output_type}")
    
    cmd = [
        sys.executable, "/tmp/llama.cpp/convert_hf_to_gguf.py",
        "--model", merged_model_path,
        "--outfile", output_path,
        "--outtype", output_type,
    ]
    
    print(f"コマンド: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"エラー:\n{result.stderr}")
        sys.exit(1)
    
    print(f"完了: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora-path", default="/home/tokusagi/tokushusagi/LLMqwen8/scam_lora")
    parser.add_argument("--base-model", default="/home/tokusagi/tokushusagi/model/qwen34B")
    parser.add_argument("--output", default="/home/tokusagi/tokushusagi/Qwen3.5-4B/Qwen3.5-4B-scam-lora-F16.gguf")
    parser.add_argument("--output-type", default="f16", choices=["f16", "f32", "q8_0"])
    parser.add_argument("--skip-merge", action="store_true", help="マージをスキップ")
    args = parser.parse_args()
    
    if not args.skip_merge:
        merged_path = merge_lora(args.lora_path, args.base_model)
    else:
        merged_path = args.base_model
    
    convert_to_gguf(merged_path, args.output, args.output_type)
