#!/usr/bin/env python3
"""llama-cpp-python動作確認スクリプト"""
import subprocess
import time
import requests
import sys
import os
import signal

def main():
    # サーバー起動
    model_path = os.path.join(os.path.dirname(__file__), "model", "Qwen3.5-4B", "Qwen3.5-4B-Q4_K_M.gguf")
    
    if not os.path.exists(model_path):
        print(f"エラー: モデルが見つかりません {model_path}")
        sys.exit(1)
    
    cmd = [
        sys.executable, "-m", "llama_cpp.server",
        "--model", model_path,
        "--host", "0.0.0.0",
        "--port", "8080",
        "--n_gpu_layers", "-1"
    ]
    
    print(f"モデル: {model_path}")
    print(f"ファイルサイズ: {os.path.getsize(model_path)/1024/1024/1024:.2f} GB")
    print("サーバーを起動中...")
    
    env = os.environ.copy()
    env["LLAMA_VK_ENABLE"] = "1"
    server = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    
    try:
        # サーバーが準備できるまで待機
        print("サーバーの起動を待機中...")
        for i in range(60):
            time.sleep(1)
            try:
                resp = requests.get("http://localhost:8080/v1/models", timeout=2)
                if resp.status_code == 200:
                    print(f"✓ サーバー起動完了 (#{i+1}秒)")
                    break
            except:
                if i % 10 == 0:
                    print(f"  待機中... ({i+1}秒)")
        else:
            print("✗ サーバーが起動しませんでした")
            server.kill()
            sys.exit(1)
        
        # テストプロンプト
        prompt = "Pythonでリスト内包表記をする方法を教えてください"
        print(f"\n=== テストプロンプト ===")
        print(f"{prompt}\n")
        
        # 推論実行
        url = "http://localhost:8080/completion"
        payload = {
            "prompt": prompt,
            "n_predict": 200,
            "temperature": 0.7,
            "top_k": 40,
            "top_p": 0.95
        }
        
        print("=== 推論結果 ===")
        response = requests.post(url, json=payload, timeout=300)
        result = response.json()
        
        # 結果表示
        content = result.get("content", result.get("text", ""))
        print(content)
        
        print("\n" + "="*60)
        print("✓ 動作確認完了！")
        print("="*60)
        
    except KeyboardInterrupt:
        print("\n中断しました")
    except Exception as e:
        print(f"\nエラー: {e}")
    finally:
        print("\nサーバーを停止中...")
        server.send_signal(signal.SIGINT)
        server.wait()
        print("停止完了")

if __name__ == "__main__":
    main()
