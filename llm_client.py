#!/usr/bin/env python3
import requests
import json

def chat_with_llm(prompt, n_predict=512, temperature=0.7):
    """
    LLMにチャットリクエストを送信
    
    Args:
        prompt: ユーザーの入力テキスト
        n_predict: 生成する最大トークン数
        temperature: 生成のランダム性 (0.0-1.0, 高いほどランダム)
    
    Returns:
        生成されたレスポンス文字列
    """
    url = "http://localhost:8080/completion"
    
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": temperature,
        "top_k": 40,
        "top_p": 0.95,
        "stop": ["<|im_end|>", "<|endoftext|>"]
    }
    
    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        result = response.json()
        return result.get("content", "")
    except requests.exceptions.ConnectionError:
        print("Error: Cannot connect to llama-cpp-python server.")
        print("Make sure the server is running: python3 run_server.py")
        return None
    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")
        return None

def chat_completion(prompt, n_predict=512, temperature=0.7):
    """
    Chat Completions API (OpenAI互換) でリクエスト
    
    Args:
        prompt: ユーザーの入力テキスト
        n_predict: 生成する最大トークン数
        temperature: 生成のランダム性 (0.0-1.0, 高いほどランダム)
    
    Returns:
        生成されたレスポンス文字列
    """
    url = "http://localhost:8080/v1/chat/completions"
    
    payload = {
        "model": "local-model",
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "n_predict": n_predict,
        "temperature": temperature,
        "top_k": 40,
        "top_p": 0.95,
        "stop": ["<|im_end|>", "<|endoftext|>"]
    }
    
    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        result = response.json()
        return result["choices"][0]["message"]["content"]
    except requests.exceptions.ConnectionError:
        print("Error: Cannot connect to llama-cpp-python server.")
        print("Make sure the server is running: python3 run_server.py")
        return None
    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")
        return None
    except (KeyError, IndexError) as e:
        print(f"Error parsing response: {e}")
        print(f"Response: {result}")
        return None

def stream_chat(prompt, n_predict=512, temperature=0.7):
    """
    Streamingでチャットリクエスト (SSE)
    
    Args:
        prompt: ユーザーの入力テキスト
        n_predict: 生成する最大トークン数
        temperature: 生成のランダム性 (0.0-1.0, 高いほどランダム)
    
    Yields:
        生成されたトークンストリーム
    """
    url = "http://localhost:8080/v1/chat/completions"
    
    payload = {
        "model": "local-model",
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "n_predict": n_predict,
        "temperature": temperature,
        "top_k": 40,
        "top_p": 0.95,
        "stream": True
    }
    
    try:
        response = requests.post(url, json=payload, stream=True)
        response.raise_for_status()
        
        full_response = ""
        for line in response.iter_lines():
            if line:
                line = line.decode("utf-8")
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                        delta = data["choices"][0]["delta"].get("content", "")
                        if delta:
                            full_response += delta
                            yield delta
                    except json.JSONDecodeError:
                        pass
        
        print()  # 改行
        print("=" * 60)
        print(f"Full response:\n{full_response}")
        print("=" * 60)
        
    except requests.exceptions.ConnectionError:
        print("Error: Cannot connect to llama-cpp-python server.")
        print("Make sure the server is running: python3 run_server.py")
    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")

def main():
    print("LLM Chat Client")
    print("Connected to: http://localhost:8080")
    print("Type your message (or 'quit' to exit)")
    print("Commands:")
    print("  /stream   - Toggle streaming mode (default: off)")
    print("  /temp X   - Set temperature (default: 0.7)")
    print("  /tokens X - Set max tokens (default: 512)")
    print("-" * 60)
    
    streaming = False
    temperature = 0.7
    max_tokens = 512
    
    while True:
        prompt = input("\nYou: ").strip()
        
        if not prompt:
            continue
        
        if prompt.lower() == "quit" or prompt.lower() == "exit":
            print("Goodbye!")
            break
        
        if prompt == "/stream":
            streaming = not streaming
            print(f"Streaming mode: {'ON' if streaming else 'OFF'}")
            continue
        
        if prompt.startswith("/temp "):
            try:
                temperature = float(prompt.split()[1])
                print(f"Temperature set to: {temperature}")
            except (ValueError, IndexError):
                print("Usage: /temp <value> (e.g., /temp 0.7)")
            continue
        
        if prompt.startswith("/tokens "):
            try:
                max_tokens = int(prompt.split()[1])
                print(f"Max tokens set to: {max_tokens}")
            except (ValueError, IndexError):
                print("Usage: /tokens <value> (e.g., /tokens 1024)")
            continue
        
        print("\nLLM: ", end="", flush=True)
        
        if streaming:
            full_response = ""
            for token in stream_chat(prompt, max_tokens, temperature):
                print(token, end="", flush=True)
                full_response += token
            print()
        else:
            response = chat_completion(prompt, max_tokens, temperature)
            if response:
                print(response)

if __name__ == "__main__":
    main()
