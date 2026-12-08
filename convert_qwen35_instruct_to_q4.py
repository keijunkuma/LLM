#!/usr/bin/env python3
"""
Download the official Qwen/Qwen3.5-4B model and convert it to Q4_K_M GGUF.

This script intentionally:
- keeps the official Hugging Face model separate from existing project models;
- does not overwrite existing output files;
- does not install or upgrade Python packages automatically;
- stops with a readable error if the local llama.cpp converter/quantizer is missing.

Run:
    python convert_qwen35_instruct_to_q4.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ID = "Qwen/Qwen3.5-4B"

# Project-specific default paths from the existing setup.
PROJECT_DIR = Path.home() / "tokushusagi"
MODEL_DIR = PROJECT_DIR / "model"
HF_DIR = MODEL_DIR / "Qwen3.5-4B-Instruct-HF"
F16_GGUF = MODEL_DIR / "Qwen3.5-4B-Instruct-F16.gguf"
Q4_GGUF = MODEL_DIR / "Qwen3.5-4B-Instruct-Q4_K_M.gguf"

LLAMA_CPP_DIR = Path.home() / ".unsloth" / "llama.cpp"
QUANTIZER_CANDIDATES = [
    LLAMA_CPP_DIR / "build" / "bin" / "llama-quantize",
    LLAMA_CPP_DIR / "build" / "bin" / "quantize",
]
CONVERTER_CANDIDATES = [
    LLAMA_CPP_DIR / "convert_hf_to_gguf.py",
    LLAMA_CPP_DIR / "convert-hf-to-gguf.py",
]


def run(command: list[str], *, cwd: Path | None = None) -> None:
    print("\n>", " ".join(map(str, command)), flush=True)
    subprocess.run(command, cwd=str(cwd) if cwd else None, check=True)


def find_existing(paths: list[Path]) -> Path | None:
    return next((p for p in paths if p.is_file()), None)


def main() -> int:
    print("=== Qwen official Instruct model -> F16 GGUF -> Q4_K_M GGUF ===")
    print(f"Source model: {REPO_ID}")
    print(f"HF model directory: {HF_DIR}")
    print(f"F16 output: {F16_GGUF}")
    print(f"Q4 output: {Q4_GGUF}")
    print()
    print("Important: allow roughly 20 GB or more of free disk space for the")
    print("downloaded weights and intermediate/output GGUF files.")
    print("This script does not modify the existing Base/LoRA model files.")

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print(
            "\nERROR: huggingface_hub is not installed in this Python environment.\n"
            "Install it in the intended environment, then run this file again.",
            file=sys.stderr,
        )
        return 2

    converter = find_existing(CONVERTER_CANDIDATES)
    quantizer = find_existing(QUANTIZER_CANDIDATES)

    if converter is None:
        print(
            "\nERROR: Could not find llama.cpp's HF-to-GGUF converter.\n"
            f"Looked in: {LLAMA_CPP_DIR}\n"
            "Update/clone llama.cpp in a separate directory, then edit "
            "CONVERTER_CANDIDATES in this script. Do not replace your existing "
            "installation until compatibility is verified.",
            file=sys.stderr,
        )
        return 2

    if quantizer is None:
        print(
            "\nERROR: Could not find the built llama-quantize executable.\n"
            f"Looked in: {LLAMA_CPP_DIR / 'build' / 'bin'}\n"
            "Build llama.cpp's quantizer in a suitable environment, then rerun.",
            file=sys.stderr,
        )
        return 2

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if Q4_GGUF.exists():
        print(f"\nERROR: Output already exists; refusing to overwrite:\n{Q4_GGUF}")
        return 2
    if F16_GGUF.exists():
        print(f"\nERROR: Intermediate output already exists; refusing to overwrite:\n{F16_GGUF}")
        print("Rename or move it manually if you want to create a fresh conversion.")
        return 2

    if not (HF_DIR / "config.json").exists():
        print("\nDownloading official Hugging Face model files...")
        try:
            snapshot_download(
                repo_id=REPO_ID,
                local_dir=str(HF_DIR),
                # Download model/tokenizer/config files; skip repo metadata.
                ignore_patterns=[".git/*"],
            )
        except Exception as exc:
            print(f"\nERROR while downloading the model: {exc}", file=sys.stderr)
            print(
                "Check network access, available disk space, and Hugging Face access.",
                file=sys.stderr,
            )
            return 2
    else:
        print("\nFound an existing downloaded model directory; reusing it.")

    if not (HF_DIR / "config.json").exists():
        print(
            f"\nERROR: config.json was not found in {HF_DIR}. "
            "The download may be incomplete.",
            file=sys.stderr,
        )
        return 2

    # llama.cpp conversion syntax: converter <HF model directory> --outfile ... --outtype f16
    print("\nConverting official model to F16 GGUF...")
    try:
        run(
            [
                sys.executable,
                str(converter),
                str(HF_DIR),
                "--outfile",
                str(F16_GGUF),
                "--outtype",
                "f16",
            ],
            cwd=LLAMA_CPP_DIR,
        )
    except subprocess.CalledProcessError as exc:
        print(f"\nERROR: GGUF conversion failed (exit code {exc.returncode}).", file=sys.stderr)
        print(
            "The installed llama.cpp converter may not support this model revision. "
            "Keep the downloaded HF files and existing models; update/test llama.cpp "
            "separately before retrying.",
            file=sys.stderr,
        )
        return exc.returncode or 1

    print("\nQuantizing F16 GGUF to Q4_K_M...")
    try:
        run(
            [
                str(quantizer),
                str(F16_GGUF),
                str(Q4_GGUF),
                "Q4_K_M",
            ]
        )
    except subprocess.CalledProcessError as exc:
        print(f"\nERROR: Quantization failed (exit code {exc.returncode}).", file=sys.stderr)
        print("The F16 intermediate file has been kept for troubleshooting.", file=sys.stderr)
        return exc.returncode or 1

    print("\nSUCCESS")
    print(f"Official HF model: {HF_DIR}")
    print(f"F16 GGUF:          {F16_GGUF} ({F16_GGUF.stat().st_size / (1024**3):.2f} GiB)")
    print(f"Q4_K_M GGUF:       {Q4_GGUF} ({Q4_GGUF.stat().st_size / (1024**3):.2f} GiB)")
    print("\nNext: test the Q4 GGUF's chat template and inference before running the benchmark.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
