from huggingface_hub import snapshot_download

# プロジェクトディレクトリを基準として、"./llm/snapshot/"にモデルファイルが保存される。

snapshot_download(repo_id = "tatsuyaaaaaaa/multilingual-e5-base-gguf", local_dir="/home/tokusagi/tokushusagi/model")
