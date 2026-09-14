from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TextStreamer
)

from peft import PeftModel

import torch
import datetime

BASE_MODEL = "/home/tokusagi/tokushusagi/model/qwen34B"
LORA_PATH = "./scam_lora"
print(torch.cuda.is_available())     # TrueにならなければCPU版が入っています
print(torch.cuda.get_device_name(0)) # 使用しているGPU名

def load_model():
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        trust_remote_code=True,
    )

    # quant_config は使用せず、bfloat16で直接読み込む
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    )

    model = PeftModel.from_pretrained(
        base_model,
        LORA_PATH,
    )
    model.eval()

    return tokenizer, model


def predict(
    tokenizer,
    model,
    transcript: str,
):
    system_prompt = """
あなたは特殊詐欺判定AIです。

出力形式:

【詐欺】
理由: ...

または

【安全】
理由: ...
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": transcript,
        },
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
    ).to("cuda")

    # streamer は処理文の直前（関数内部）で定義します
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            streamer=streamer,
        )

    result = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )

    return result


def main():
    tokenizer, model = load_model()
    log_file = "output4B.log"

    # コード内で検証したい通話内容をトリプルクォート（"""）で記述
    test_transcripts = [
        """も し も し
あ 、 も し も し
は い
あ 、 あ の さ 、 そ っ ち の 方 に な ん か 朝 、 電
話 が 入 っ て な か っ た ?
電 話 ?
う ん 、 あ の 携 帯 電 話 の 落 と し 物 の 件 で
入 っ て な い で す
あ 、 聞 い て な い ?
は い 、 ど な た で す か ?
ゆ た か だ よ
ゆ た か 、 あ っ
う ん 、 朝 、 携 帯 電 話 な く し ち ゃ っ て さ
な く し ち ゃ っ た の ?
そ う 、 仕 事 行 く と き に
ふ ん
一 応 、 交 番 の 方 に も う 話 は し て あ る ん だ
け ど
う ん
も し 見 つ か っ た ら 電 話 来 る っ て 言 っ て た
か ら
う ん
そ う そ う 、 う ち の 番 号 を
ほ ん な 、 ま だ 、 電 話 誰 も 掛 け て な い
あ 、 じ ゃ 、 掛 か っ て き て な い ?
お と し も の の 件 で
う ん 、 な ん に も 電 話 は な か っ た
い ま 、 は じ め て
じ ゃ あ 、 か か っ て き た ら
そ う そ う
そ れ で 、 気 を つ け な い と ね
う ん 、 今 日 ど こ か 出 か け る ?
今 日 ?
う ん
出 か け な い で 、 お る わ
は い
う ん
う ー ん 、 一 応 ほ ら 、 あ の 悪 用 さ れ な い よ
う に さ 、 携 帯 の 方 は 警 察 に 止 め て も ら っ
た か ら
う ん
今 は 使 え な い よ う に は し て も ら っ た ん だ
け ど
う ん う ん
だ か ら 、 い ま 携 帯 が 使 え な い よ う に な っ
ち ゃ っ て る か ら さ
う ん
ま た 仕 事 の 時 間 の あ る と き に こ っ ち か ら
電 話 か け る か ら
は い は い は い は い
も し か か っ て き た ら 、 お 願 い
は い
う ん 、 は い は い
( 電 話 断 )
""",
        # 必要に応じてカンマ区切りで追加できます
    ]

    print(f"--- 自動判定を開始します（ログ保存先: {log_file}） ---")

    for idx, text in enumerate(test_transcripts, 1):
        text = text.strip()
        if not text:
            continue

        print(f"\n===== テストデータ {idx} =====")
        print(f"【入力文章】:\n{text}")

        result = predict(
            tokenizer,
            model,
            text,
        )

        print("\n【判定結果】")
        print(result)

        # ログファイルへの保存処理
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"=== [{timestamp}] (データ {idx}) ===\n")
            f.write(f"【入力文章】:\n{text}\n")
            f.write(f"【判定結果】:\n{result}\n\n")

        print(f"(ログを {log_file} に追記しました)")


if __name__ == "__main__":
    main()