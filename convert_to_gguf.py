#!/usr/bin/env python3
"""Convert a local Hugging Face model (or HF Hub cache repo directory) to GGUF.

Supports the output types llama.cpp's ``convert_hf_to_gguf.py`` can write
directly (F16 / BF16 / Q8_0). It does not perform K-quant quantization
(Q4_K_M etc.), merge LoRA weights, download models, or modify the source
model directory.

    python convert_to_gguf.py <model_dir> --outtype f16
    python convert_to_gguf.py <model_dir> --outtype q8_0
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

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


def main(argv: list[str] | None = None, default_outtype: str = "f16") -> int:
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


if __name__ == "__main__":
    raise SystemExit(main())
