#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GGUF変換スクリプト集（旧 convert_*.py を統合）。

    usage: python convert.py <command> [options]

    commands:
      gguf         HFモデルをF16/BF16/Q8_0 GGUFへ変換 (旧 convert_to_gguf.py / convert_base_to_{f16,q8}_gguf.py)
      instruct-q4  公式Qwen3.5-4BをダウンロードしQ4_K_M GGUFへ変換 (旧 convert_qwen35_instruct_to_q4.py)

    各コマンドのオプション: python convert.py <command> --help

例:
    python convert.py gguf <model_dir> --outtype f16
    python convert.py gguf <model_dir> --outtype q8_0
    python convert.py instruct-q4
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


# ============================================================================
# gguf: HFモデル → F16/BF16/Q8_0 GGUF（旧 convert_to_gguf.py）
# ============================================================================
# Convert a local Hugging Face model (or HF Hub cache repo directory) to GGUF.
#
# Supports the output types llama.cpp's ``convert_hf_to_gguf.py`` can write
# directly (F16 / BF16 / Q8_0). It does not perform K-quant quantization
# (Q4_K_M etc.), merge LoRA weights, download models, or modify the source
# model directory.
#
#     python convert.py gguf <model_dir> --outtype f16
#     python convert.py gguf <model_dir> --outtype q8_0

DEFAULT_LLAMA_CPP = Path.home() / ".unsloth" / "llama.cpp"
DEFAULT_MODEL_DIR = Path.home() / "tokushusagi" / "model"


@dataclass(frozen=True)
class OutType:
    name: str     # value passed to --outtype
    display: str  # human readable name / file suffix
    description: str
    note: str


OUT_TYPES = {
    "f16": OutType(
        "f16", "F16",
        "Hugging Face形式のBaseモデルをF16 GGUFへ変換します（量子化ではありません）。",
        "※これはF16形式への変換です。Q4/Q5/Q6/Q8などへの量子化は別工程です。",
    ),
    "bf16": OutType(
        "bf16", "BF16",
        "Hugging Face形式のBaseモデルをBF16 GGUFへ変換します（量子化ではありません）。",
        "※これはBF16形式への変換です。Q4/Q5/Q6/Q8などへの量子化は別工程です。",
    ),
    "q8_0": OutType(
        "q8_0", "Q8_0",
        "Hugging Face形式のBaseモデルをQ8_0 GGUFへ直接変換します。",
        "※Q8_0形式で直接変換しました。LoRAはこのファイルには含まれていません。",
    ),
}


def default_output(outtype: OutType) -> Path:
    return DEFAULT_MODEL_DIR / f"Qwen3.5-4B-Base.{outtype.display}.gguf"


def has_model_files(folder: Path) -> bool:
    if not (folder / "config.json").is_file():
        return False
    patterns = ("*.safetensors", "*.safetensors.index.json", "pytorch_model*.bin", "pytorch_model*.bin.index.json")
    return any(any(folder.glob(pattern)) for pattern in patterns)


def resolve_hf_model_dir(path: Path) -> Path:
    """Accept either a snapshot directory or models--ORG--REPO HF cache root."""
    path = path.expanduser()
    if not path.exists() or not path.is_dir():
        raise FileNotFoundError(f"モデルディレクトリがありません: {path}")

    if has_model_files(path):
        return path.resolve()

    snapshots = path / "snapshots"
    if snapshots.is_dir():
        # Prefer the snapshot referenced by refs/main, when available.
        main_ref = path / "refs" / "main"
        if main_ref.is_file():
            revision = main_ref.read_text(encoding="utf-8").strip()
            candidate = snapshots / revision
            if has_model_files(candidate):
                return candidate.resolve()

        candidates = [p for p in snapshots.iterdir() if p.is_dir() and has_model_files(p)]
        if candidates:
            candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return candidates[0].resolve()

    raise FileNotFoundError(
        "指定先に config.json と safetensors/bin の重みが見つかりません。\n"
        "HFキャッシュのリポジトリ直下ではなく snapshots/<revision> を指定するか、\n"
        "モデルファイルが揃ったディレクトリを指定してください。"
    )


def gguf_main(argv: list[str] | None = None, default_outtype: str = "f16") -> int:
    parser = argparse.ArgumentParser(description=OUT_TYPES[default_outtype].description)
    parser.add_argument(
        "--outtype",
        choices=sorted(OUT_TYPES),
        default=default_outtype,
        help=f"出力形式（既定: {default_outtype}）",
    )
    parser.add_argument(
        "model_dir",
        help="HFモデルのディレクトリ、または models--ORG--REPO 形式のキャッシュディレクトリ",
    )
    parser.add_argument(
        "--llama-cpp-dir",
        type=Path,
        default=DEFAULT_LLAMA_CPP,
        help=f"llama.cppのソースディレクトリ（既定: {DEFAULT_LLAMA_CPP}）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"出力GGUF（既定: {DEFAULT_MODEL_DIR}/Qwen3.5-4B-Base.<OUTTYPE>.gguf）",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="convert_hf_to_gguf.pyを実行するPython（既定: 現在のPython）",
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=12.0,
        help="変換前に必要とする出力先の空き容量（GiB、既定: 12）",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="出力ファイルが既にある場合に上書きを許可する",
    )
    args = parser.parse_args(argv)
    outtype = OUT_TYPES[args.outtype]

    try:
        model_dir = resolve_hf_model_dir(Path(args.model_dir))
    except (FileNotFoundError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    llama_cpp_dir = args.llama_cpp_dir.expanduser().resolve()
    converter = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not converter.is_file():
        print(f"[ERROR] 変換スクリプトがありません: {converter}", file=sys.stderr)
        print("--llama-cpp-dir で llama.cpp のソースディレクトリを指定してください。", file=sys.stderr)
        return 2

    output = (args.output or default_output(outtype)).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output = output.resolve()

    if output.exists() and not args.overwrite:
        print(f"[ERROR] 出力ファイルが既にあります: {output}", file=sys.stderr)
        print("上書きする場合だけ --overwrite を付けてください。", file=sys.stderr)
        return 2

    free_gib = os.statvfs(output.parent).f_bavail * os.statvfs(output.parent).f_frsize / (1024 ** 3)
    if free_gib < args.min_free_gb:
        print(
            f"[ERROR] 空き容量が不足しています。空き: {free_gib:.1f} GiB / "
            f"必要目安: {args.min_free_gb:.1f} GiB",
            file=sys.stderr,
        )
        return 2

    cmd = [
        args.python,
        str(converter),
        str(model_dir),
        "--outfile",
        str(output),
        "--outtype",
        outtype.name,
    ]

    print(f"=== {outtype.display} GGUF変換 ===")
    print(f"入力モデル : {model_dir}")
    print(f"変換スクリプト: {converter}")
    print(f"出力先     : {output}")
    print(f"空き容量   : {free_gib:.1f} GiB")
    print("実行コマンド:", " ".join(subprocess.list2cmdline([p]) for p in cmd))
    print("\n変換を開始します。元のモデルファイルは変更しません。\n")

    try:
        result = subprocess.run(cmd, check=False)
    except FileNotFoundError as exc:
        print(f"[ERROR] Python実行ファイルが見つかりません: {exc}", file=sys.stderr)
        return 2

    if result.returncode != 0:
        print(f"[ERROR] 変換に失敗しました（終了コード: {result.returncode}）。", file=sys.stderr)
        print("エラー出力を確認してください。入力モデルや既存ファイルは削除していません。", file=sys.stderr)
        return result.returncode or 1

    if not output.is_file() or output.stat().st_size == 0:
        print("[ERROR] 変換コマンドは終了しましたが、出力ファイルを確認できません。", file=sys.stderr)
        return 1

    size_gib = output.stat().st_size / (1024 ** 3)
    print(f"\n[OK] {outtype.display} GGUFを作成しました: {output}")
    print(f"サイズ: {size_gib:.2f} GiB")
    print(outtype.note)
    return 0


# ============================================================================
# instruct-q4: 公式Qwen3.5-4B → Q4_K_M GGUF（旧 convert_qwen35_instruct_to_q4.py）
# ============================================================================
# Download the official Qwen/Qwen3.5-4B model and convert it to Q4_K_M GGUF.
#
# This script intentionally:
# - keeps the official Hugging Face model separate from existing project models;
# - does not overwrite existing output files;
# - does not install or upgrade Python packages automatically;
# - stops with a readable error if the local llama.cpp converter/quantizer is missing.
#
# Run:
#     python convert.py instruct-q4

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


def instruct_q4_main() -> int:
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


# ============================================================================
# コマンド振り分け
# ============================================================================

def _run_command(commands: dict, argv: list[str] | None, prog: str, usage: str) -> int:
    """``python {prog} <command> [options]`` を各セクションのmainへ振り分ける。"""
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(usage)
        return 0 if argv else 2
    command, rest = argv[0], argv[1:]
    if command not in commands:
        print(f"[ERROR] 不明なコマンドです: {command}\n", file=sys.stderr)
        print(usage, file=sys.stderr)
        return 2
    # 各セクションの argparse がそのまま sys.argv を読めるようにする
    sys.argv = [f"{prog} {command}", *rest]
    return commands[command]()


USAGE = """usage: python convert.py <command> [options]

commands:
  gguf         HFモデルをF16/BF16/Q8_0 GGUFへ変換 (旧 convert_to_gguf.py / convert_base_to_{f16,q8}_gguf.py)
  instruct-q4  公式Qwen3.5-4BをダウンロードしQ4_K_M GGUFへ変換 (旧 convert_qwen35_instruct_to_q4.py)

各コマンドのオプション: python convert.py <command> --help"""

COMMANDS = {
    "gguf": gguf_main,
    "instruct-q4": instruct_q4_main,
}


def main(argv: list[str] | None = None) -> int:
    return _run_command(COMMANDS, argv, "convert.py", USAGE)


if __name__ == "__main__":
    raise SystemExit(main())
