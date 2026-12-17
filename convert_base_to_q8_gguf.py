#!/usr/bin/env python3
"""Backward-compatible entry point: convert a Hugging Face model to Q8_0 GGUF.

Equivalent to ``python convert_to_gguf.py <model_dir> --outtype q8_0``.
"""
from convert_to_gguf import main

if __name__ == "__main__":
    raise SystemExit(main(default_outtype="q8_0"))
