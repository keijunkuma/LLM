#!/usr/bin/env python3
import subprocess
import sys
import signal
import os

def main():
    model_path = os.path.join(os.path.dirname(__file__), "Qwen3.5-4B", "Qwen3.5-4B-Q4_K_M.gguf")
    lora_path = os.path.join(os.path.dirname(__file__), "Qwen3.5-4B", "scam-lora.gguf")
    use_lora = os.path.exists(lora_path)
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        sys.exit(1)
    
    env = os.environ.copy()
    env["LLAMA_VK_ENABLE"] = "1"
    
    print(f"Starting llama-cpp-python server with Vulkan backend")
    print(f"Server will be available at: http://localhost:8080")
    print("Press Ctrl+C to stop the server")
    print("-" * 60)
    
    cmd = [
        sys.executable, "-m", "llama_cpp.server",
        "--model", model_path,
        "--host", "0.0.0.0",
        "--port", "8080",
        "--n_gpu_layers", "-1"
    ]
    
    if use_lora:
        cmd.extend(["--lora_path", lora_path])
        print(f"LoRA adapter loaded: scam-lora.gguf")
    else:
        print("No LoRA adapter found, running base model only")
    
    process = subprocess.Popen(cmd, env=env)
    
    try:
        process.wait()
    except KeyboardInterrupt:
        print("\nStopping server...")
        process.send_signal(signal.SIGINT)
        process.wait()
        print("Server stopped.")

if __name__ == "__main__":
    main()
