import json
import random

# ==========================================
# 設定項目
# ==========================================
input_file = "train.jsonl"
train_output_file = "train_stratified.jsonl"
val_output_file = "val_stratified.jsonl"
val_ratio = 0.3  # 評価用データの割合（10%）
random_seed = 42  # 再現性を確保するためのシード値

# 1. データをラベルごとに分類して読み込む
sagi_lines = []
anzen_lines = []
other_lines = []

with open(input_file, "r", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        try:
            data = json.loads(line)
            # assistantのメッセージから【詐欺】か【安全】かを判別
            assistant_content = ""
            for msg in data.get("messages", []):
                if msg.get("role") == "assistant":
                    assistant_content = msg.get("content", "")
                    break
            
            if "【詐欺】" in assistant_content:
                sagi_lines.append(line)
            elif "【安全】" in assistant_content:
                anzen_lines.append(line)
            else:
                other_lines.append(line)
        except json.JSONDecodeError:
            other_lines.append(line)

# 2. 再現性のためにシードを固定してシャッフル
random.seed(random_seed)
random.shuffle(sagi_lines)
random.shuffle(anzen_lines)
random.shuffle(other_lines)

# 3. 各グループごとに比率を維持して分割する関数
def split_stratified(lines, ratio):
    total = len(lines)
    if total == 0:
        return [], []
    
    # 分割数を計算（データ数が少なくても最低1件は評価用に回す対策）
    val_size = int(total * ratio)
    if val_size == 0 and total > 0:
        val_size = 1
        
    return lines[val_size:], lines[:val_size]

train_sagi, val_sagi = split_stratified(sagi_lines, val_ratio)
train_anzen, val_anzen = split_stratified(anzen_lines, val_ratio)
train_other, val_other = split_stratified(other_lines, val_ratio)

# 4. 訓練用と評価用でそれぞれ結合
train_all = train_sagi + train_anzen + train_other
val_all = val_sagi + val_anzen + val_other

# 5. 特定のラベルが連続しないように最終シャッフル
random.shuffle(train_all)
random.shuffle(val_all)

# 6. ファイルへの書き出し
with open(train_output_file, "w", encoding="utf-8") as f:
    f.writelines(train_all)

with open(val_output_file, "w", encoding="utf-8") as f:
    f.writelines(val_all)

# 分割結果のレポートを表示
print("=== 層化分割が完了しました ===")
print(f"元データ合計 : {len(sagi_lines) + len(anzen_lines) + len(other_lines)} 件 (詐欺: {len(sagi_lines)} / 安全: {len(anzen_lines)})")
print(f"訓練用データ : {len(train_all)} 件 (詐欺: {len(train_sagi)} / 安全: {len(train_anzen)}) -> {train_output_file}")
print(f"評価用データ : {len(val_all)} 件 (詐欺: {len(val_sagi)} / 安全: {len(val_anzen)}) -> {val_output_file}")