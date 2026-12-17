# 特殊詐欺 電話判定LLM（tokushusagi）

電話の会話文を読み、**特殊詐欺（オレオレ詐欺・還付金詐欺・警察官なりすましなど）かどうか**を判定する
小型LLMを作るための研究用リポジトリです。

> **まず結論**：このプロジェクトの本線は
> 「**Qwen3.5-4B に詐欺会話を追加学習（LoRA）させ → GGUF形式に変換し → llama.cpp で動かして評価する**」です。
> 初めて読む人は「[全体の流れ](#全体の流れ)」→「[ディレクトリ案内](#ディレクトリ案内)」→「[まず動かしてみる](#まず動かしてみる)」の順に読んでください。

---

## 目次

1. [用語ミニ辞典](#用語ミニ辞典)
2. [全体の流れ](#全体の流れ)
3. [ディレクトリ案内](#ディレクトリ案内)
4. [主なスクリプトの使い方](#主なスクリプトの使い方)
5. [まず動かしてみる](#まず動かしてみる)
6. [データの形式](#データの形式)
7. [これまでの評価結果](#これまでの評価結果)
8. [環境構築](#環境構築)
9. [ハマりどころ・注意点](#ハマりどころ注意点)

---

## 用語ミニ辞典

コードやファイル名に出てくる言葉です。わからなくなったらここに戻ってきてください。

| 用語 | ざっくり言うと |
|---|---|
| **LLM** | 大規模言語モデル。文章を読んで文章を返すAI。 |
| **Qwen3 / Qwen3.5-4B** | Alibaba製のLLM。「4B」はパラメータが40億個という意味（小さめで手元のGPUでも動く）。 |
| **Base / Instruct（IT）** | Base＝素のモデル。Instruct＝会話向けに調整済みのモデル。このプロジェクトは主に **Base に自分たちで追加学習**している。 |
| **ファインチューニング** | 既存モデルに追加で学習させ、特定の仕事（ここでは詐欺判定）を得意にさせること。 |
| **LoRA / QLoRA** | ファインチューニングの省メモリ版。モデル本体は変えずに小さな「差分（アダプター）」だけを学習する。QLoRA はモデルを4bitに圧縮した状態でLoRA学習する方式。 |
| **GGUF** | llama.cpp で使うモデルファイル形式（`.gguf`）。1ファイルで持ち運べる。 |
| **量子化（Q4_K_M / Q6_K / Q8_0 / F16 / BF16）** | モデルの数値を粗くしてファイルを小さく・速くすること。数字が小さいほど軽いが精度は落ちやすい。F16/BF16 は量子化なし（ほぼ元の精度）。 |
| **llama.cpp / llama-server / llama-cpp-python** | GGUFモデルを動かすソフト。`llama-server` はHTTPサーバーとして起動し、`llama-cpp-python` はPythonから直接使う。 |
| **RAG** | 判定の前に、詐欺の手口集（知識ベース）から似た事例を検索してプロンプトに添える手法。 |
| **MoE / エキスパート / 枝刈り** | MoE＝内部に多数の「専門家（エキスパート）」を持つモデル。枝刈り＝使われていない専門家を削ってモデルを軽くする実験。 |
| **fraud / normal** | 判定ラベル。fraud＝詐欺、normal＝詐欺ではない。スクリプトによっては `【詐欺】/【安全】` や `non_fraud` / `hold`（判断保留）も使う。 |
| **適合率・再現率・F1** | 評価指標。適合率＝「詐欺」と判定したうち本当に詐欺だった割合（誤検知の少なさ）。再現率＝本物の詐欺のうち見つけられた割合（見逃しの少なさ）。F1＝両者のバランス。 |

---

## 全体の流れ

```mermaid
flowchart LR
    A["① データを作る<br/>deta/ ・ LLMqwen8/"] --> B["② 追加学習（QLoRA）<br/>train_qwen3_qlora.py<br/>LLMqwen8/qlora.py"]
    B --> C["③ GGUFに変換<br/>merge_lora_to_gguf.py<br/>convert.py"]
    C --> D["④ モデルを動かす<br/>llama-server / run_server.py"]
    D --> E["⑤ 評価する<br/>evaluate.py ・ fraud_eval.py<br/>rag/"]
    E --> F["⑥ 結果を見る<br/>results/ ・ rag/results/"]
```

1. **データを作る**：詐欺・通常の会話文を、テンプレートから自動生成したり、CSVから学習用JSONLに変換したりする。
2. **追加学習**：Qwen のBaseモデルに QLoRA で詐欺判定を学習させ、LoRAアダプターを作る。
   - 最新のLoRA（`Qwen3.5-4B-Base` 用、愛称 **ZenSagi / zenbusagi**）は **Unsloth Studio** で学習したもの（`export_metadata.json` 参照）。
3. **GGUFに変換**：Hugging Face形式のモデルやLoRAを、llama.cpp 用の `.gguf` に変換する。
4. **モデルを動かす**：`llama-server` でHTTPサーバーとして起動する（評価スクリプトの既定ポートは **18082**）。
5. **評価する**：テスト用の会話を流して、正解ラベルと比べて精度を測る。
6. **結果を見る**：CSV / JSON で `results/` などに保存される。

本線とは別に、**モデル軽量化の実験**（MoEの枝刈り、語彙の削減）もリポジトリに入っています。

---

## ディレクトリ案内

★ が付いているものが本線（いま使われているもの）です。

### ルート直下のスクリプト

| ファイル | 役割 |
|---|---|
| ★ `evaluate.py` | **評価スクリプト集**。サブコマンドで評価方法を選ぶ（[使い方](#evaluatepy評価)）。 |
| ★ `fraud_eval.py` | 評価の**共通処理**（ラベル判定・指標計算など）＋ llama-cpp-python で直接モデルを動かす**運用想定評価**。 |
| ★ `convert.py` | **GGUF変換スクリプト集**（[使い方](#convertpygguf変換)）。 |
| `train_qwen3_qlora.py` | Qwen3-4B Base の QLoRA 学習（`LLMqwen8/train.jsonl` を使用、出力は `./scam_lora`）。 |
| `merge_lora_to_gguf.py` | 学習したLoRAをBaseモデルに合体（マージ）してからGGUFに変換する。 |
| `run_server.py` | llama-cpp-python のサーバーを起動（ポート8080、Vulkan使用）。 |
| `llm_client.py` | `run_server.py` で起動したサーバーに話しかける簡易クライアント。 |
| `test_llama.py` | llama-cpp-python サーバーの動作確認（起動 → 1回推論 → 終了）。 |
| `test_qwen35_chat_no_think.py` | 「思考モードOFF」で特定の3件だけ判定させる確認用。 |
| `LLMireruyatu.py` | Hugging Face からモデル（埋め込みモデル）をダウンロードするだけのメモ的スクリプト。 |
| `gaidorainkakunin.py` | モデルが危険な質問を断るか（ガードレール）の確認。 |
| `tokusagikakunin.py` | 枝刈り＋LoRAしたQwenモデルで詐欺判定を1件試す。 |
| `taiwakakunin.py` | 枝刈りした DeepSeek モデルと1回会話してみる。 |

### ルート直下のデータ・その他

| ファイル | 中身 |
|---|---|
| ★ `test_mixed_eval.jsonl` | **主な評価データ**（102件、fraud 51 / normal 51）。 |
| `test_real_scam_cases_augmented.jsonl` | 警察提供資料をもとにした実例ベースの詐欺会話（6件、個人情報は架空に置換済み）。 |
| `export_metadata.json` | ZenSagi LoRA の学習元（`Qwen/Qwen3.5-4B-Base`、Unsloth Studio）の記録。`zensagi/` にも同じもの。 |
| `expert_scores.pt` / `mikaesi.txt` | MoE枝刈り実験で計算した「各エキスパートの重要度」とその中身の書き出し。 |
| `output1.log` | `train_qwen3_qlora.py` の学習ログ。 |
| `processor_config.json` | Qwen の画像処理設定（モデルに付属していたもの。本線では未使用）。 |

### フォルダ

| フォルダ | 中身 |
|---|---|
| ★ `results/` | 評価結果（CSV / JSON / レポート）。フォルダ名が実験名。 |
| ★ `rag/` | **RAG評価**。`rag_knowledge_base.jsonl`（手口の知識ベース7件）と評価スクリプト、`rag/results/`（結果）。 |
| ★ `jsondata/` | 学習・評価用データ置き場（[データの形式](#データの形式)）。 |
| `qwen35_gguf_eval_promptwise_results/` | Base / LoRA × Q4 / BF16 の4条件をプロンプト別に比べた評価結果とサーバーログ。 |
| `LLMqwen8/` | Qwen3-4B 用の学習データ作成と学習。`calls.csv` → `convert_dataset.py` → `train.jsonl` → `detabunkatu.py`（学習7:評価3に分割）→ `qlora.py`（学習）→ `seidokekka.py`（判定を試す）。 |
| `deta/` | テンプレートから詐欺会話データを自動生成するスクリプト（`deta1.py` が詳細版、`detaf.py` が拡張版でCSV出力）。 |
| `LLMqwen/` | **実験**：Qwen MoE モデルのエキスパート枝刈り。`kyaribure.py`（重要度を測る）→ `edagari.py`（削る）→ `qlora.py`（削った後に回復学習）。 |
| `LLMdeep/` | **実験**：DeepSeek MoE モデルで同じ枝刈り。 |
| `google/` | **実験**：Gemma の語彙を日本語・英語だけに削って軽くする（`gemma.py` → `kari.py`）。 |
| `tests/` | `fraud_eval.py` の単体テスト。 |

> 💡 ファイル名はローマ字が多いです：`deta`＝データ、`detabunkatu`＝データ分割、`seidokekka`＝精度結果、`kyaribure`＝キャリブレーション、`edagari`＝枝刈り、`hyouka`＝評価、`kakunin`＝確認、`mikaesi`＝見返し、`kari`＝刈り。

---

## 主なスクリプトの使い方

### `evaluate.py`（評価）

```bash
python evaluate.py <コマンド> [オプション]
python evaluate.py                 # コマンド一覧を表示
python evaluate.py q6k-chat --help # 各コマンドのオプションを表示
```

| コマンド | 何をするか | モデルの動かし方 |
|---|---|---|
| `q6k-chat` | ★ Chat形式・思考OFFで fraud/normal の二択評価 | llama-server（HTTP） |
| `q6k-http` | 文章補完形式で二択評価 | llama-server（HTTP） |
| `openai-api` | LM Studio / vLLM などOpenAI互換APIで二択評価 | HTTP（`openai` ライブラリ） |
| `qwen35-gguf` | Base / Instruct / Base+LoRA の GGUF を並べて比較 | llama-cpp-python（直接） |
| `instruct-vs-lora` | Instruct単体 vs Base+LoRA を72件で比較（引数不要） | llama-cpp-python（直接） |
| `hf-local` | Transformers + PEFT（GGUFにしていないモデル）で評価 | PyTorch（GPU） |

### `fraud_eval.py`（運用想定評価）

llama-cpp-python で Base(+LoRA) を直接読み込み、判定に加えて「割合（%）」と「理由」も出させる評価です。

```bash
python fraud_eval.py --mode smoke                                  # 1件だけ動作確認
python fraud_eval.py --mode benchmark --test-jsonl jsondata/independent_fraud_evaluation_qwen35.jsonl
python fraud_eval.py --mode transcript --transcript 通話.txt        # 5分の通話を途中経過ごとに判定
```

### `convert.py`（GGUF変換）

```bash
python convert.py gguf <HFモデルのフォルダ> --outtype f16    # F16 / BF16 / Q8_0 に変換
python convert.py instruct-q4                               # 公式 Qwen3.5-4B をDLして Q4_K_M まで作る
```

※ llama.cpp 本体（既定 `~/.unsloth/llama.cpp`）が必要です。

### `rag/`（RAGあり・なし比較）

| スクリプト | 検索方法 |
|---|---|
| `evaluate_q6k_rag.py` | 文字n-gramのTF-IDF（追加ライブラリ不要） |
| `evaluate_q6k_rag_embedding.py` | multilingual-E5 埋め込み（`sentence-transformers`） |
| `evaluate_q6k_rag_embedding_legacy_prompt.py` | E5埋め込みのGGUF版（llama-cpp-python）＋旧プロンプト |
| `mukasino.py` | 旧プロンプトのまま検索だけE5に置き換えた版（「昔の」設定） |

いずれも「RAGなし」と「RAGあり」を同じデータで続けて評価し、差を出します。

---

## まず動かしてみる

一番シンプルな「学習済みモデルを llama-server で動かして評価する」手順です。

**1. モデルを用意する**（リポジトリには入っていません。研究室のマシンの `~/tokushusagi/model/` などにあります）

- Base モデル: `Qwen3.5-4B-Base.Q4_K_M.gguf` など
- LoRA: `Qwen3.5-4B-Base-lora-f16.gguf` など

**2. llama-server を起動する**（別のターミナルで。コマンドは一例です）

```bash
llama-server -m model/Qwen3.5-4B-Base.Q4_K_M.gguf \
  --lora model/Qwen3.5-4B-Base-lora-f16.gguf \
  --port 18082 --alias Qwen3.5-4B-ZenSagi -ngl 99
```

**3. 評価する**

```bash
python evaluate.py q6k-chat --data test_mixed_eval.jsonl --output-dir results/my_first_eval --limit 5
```

`--limit 5` で5件だけ試せます。問題なければ外して全102件を流します。
終わると `results/my_first_eval/` に `predictions_日時.csv`（1件ずつの結果）と `summary_日時.json`（精度のまとめ）ができます。

> 通話本文は既定では結果ファイルに保存されません（`--save-transcripts` を付けたときだけ保存）。

---

## データの形式

すべて **JSONL**（1行に1件のJSON）です。

**評価データ**（`test_mixed_eval.jsonl` など）

```json
{"id": "normal_0071_case_a", "gold_label": "normal",
 "conversation": [{"speaker": "発信側", "text": "鉄道案内センターです。…"},
                  {"speaker": "着信側", "text": "遅れがないと分かって安心しました。"}],
 "scenario_type": "鉄道の運行案内"}
```

- `gold_label` が正解（`fraud` / `normal`）、`conversation` が会話本体。

**学習データ**（`LLMqwen8/train*.jsonl`、`jsondata/qwen35_4b_base_qlora_dataset_200.jsonl`）

```json
{"messages": [{"role": "system", "content": "あなたは特殊詐欺の専門判定AIです。…"},
              {"role": "user", "content": "（会話）"},
              {"role": "assistant", "content": "【詐欺】…理由…"}]}
```

- チャット形式。`assistant` の答えをモデルに真似させる。

**`jsondata/` の一覧**

| ファイル | 件数 | 用途 |
|---|---:|---|
| `independent_fraud_evaluation_qwen35.jsonl` | 72 | 学習に使っていない独立評価用（完了会話60＋途中会話12） |
| `qwen35_4b_base_qlora_dataset_200.jsonl` | 200 | Qwen3.5-4B Base の QLoRA 学習用 |
| `sagidataset.jsonl` / `fraud_conversation_data.jsonl` | 50 | `deta/` で生成した詐欺会話（枝刈り実験の重要度計算にも使用） |
| `fraud_calibration_data.jsonl` | 5313 | 詐欺／通常のラベル付き短文（詐欺の種類・危険度つき） |

---

## これまでの評価結果

詳細は `results/` と `rag/results/` を見てください。代表的なものだけ抜粋します（**すべて合成データでの結果で、実際の通話での性能を保証するものではありません**）。

| 実験 | 条件 | Accuracy | F1(詐欺) |
|---|---|---:|---:|
| `results/eval_q6k_chat` | ZenSagi（Q6_K）・Chat形式・102件 | 88.2% | 89.3% |
| `results/eval_q6k_rag_full` | ZenSagi（Q6_K）・TF-IDF RAG・RAGなし／あり | 98.0% / 98.0% | 98.0% / 98.0% |
| `rag/results/eval_legacy_prompt_embedding` | E5埋め込みRAG・RAGなし／あり | 98.0% / 99.0% | 98.0% / 99.0% |
| `rag/results/eval_real_scam_cases` | 実例ベース6件・RAGなし／あり | 100% / 83.3% | 100% / 90.9% |

`results/eval72_instruct_vs_trained_lora`（72件、完了会話60件）では、
**Instruct（追加学習なし）は全部を「詐欺」と答えてしまい F1 66.7%**、
**Base＋学習済みLoRA は F1 88.9%・誤検知0%・推論も約5倍速い**、という結果でした。

---

## 環境構築

研究室のマシン（NVIDIA GPU・Linux・Python 3.12・venv）で動かす前提で書かれています。
リポジトリ全体の `requirements.txt` はまだないので、やりたいことに応じて入れてください。

| やりたいこと | 必要なもの |
|---|---|
| `evaluate.py q6k-chat` / `q6k-http`、`rag/evaluate_q6k_rag.py` | Python標準ライブラリのみ ＋ 起動済みの llama-server |
| `evaluate.py openai-api` | `openai` |
| `evaluate.py qwen35-gguf` / `instruct-vs-lora`、`fraud_eval.py` | `llama-cpp-python`（GPU/Vulkan対応ビルド推奨） |
| `evaluate.py hf-local`、学習（`train_qwen3_qlora.py` など） | `torch` `transformers` `peft` `trl` `datasets` `bitsandbytes` `accelerate` `pandas` `scikit-learn`（一部は `LLMqwen8/requirements.txt`） |
| RAGの埋め込み版 | `sentence-transformers` `numpy` |
| `convert.py` | llama.cpp 本体（`convert_hf_to_gguf.py` と `llama-quantize`）、`huggingface_hub` |

```bash
python -m venv venv
source venv/bin/activate
pip install llama-cpp-python openai          # 例：評価だけしたい場合
```

テスト（ライブラリ不要）：

```bash
python -m unittest discover tests
```

---

## ハマりどころ・注意点

- **パスが研究室マシン前提**：多くのスクリプトに `/home/tokusagi/tokushusagi/...` が直接書かれています。自分の環境で動かすときは `--data` などのオプションで指定するか、スクリプト冒頭のパスを書き換えてください。
- **モデル本体はリポジトリに入っていない**：`*.gguf` や `model/` は `.gitignore` で除外しています（大きすぎるため）。
- **思考モードに注意**：Qwen3.5 は答えの前に長い「考え中」を出すことがあります。評価では `enable_thinking=False` で止めています。止めないと出力が生成上限で途中で切れ、判定不能になりやすいです（`eval72_instruct_vs_trained_lora` では Instruct の72件すべてが生成上限に達し、形式不備になりました）。
- **ラベルの表記がスクリプトごとに違う**：`fraud/normal`、`【詐欺】/【安全】`、`fraud/non_fraud/hold` が混在しています。比べるときは注意。
- **結果は合成データ中心**：評価データの多くはChatGPTなどで作った合成会話です。実通話での性能とは別物として扱ってください。
- **実験フォルダ（`LLMqwen/` `LLMdeep/` `google/`）は単体では動かないものもある**：例えば `google/kari.py` は `gemma.py` の続きとして書かれています。

---

わからないことがあれば、まず [用語ミニ辞典](#用語ミニ辞典) と [全体の流れ](#全体の流れ) を見返して、それでも不明なら気軽に聞いてください。
