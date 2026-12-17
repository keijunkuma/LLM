#!/usr/bin/env python3
"""Backward-compatible entry point: convert a Hugging Face model to F16 GGUF.

Equivalent to ``python convert_to_gguf.py <model_dir> --outtype f16``.
"""
from convert_to_gguf import main

if __name__ == "__main__":
    raise SystemExit(main(default_outtype="f16"))
