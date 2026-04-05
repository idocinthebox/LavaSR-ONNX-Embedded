#!/usr/bin/env python3
"""
LavaSR ONNX Embedded — command-line speech enhancement.

Usage:
    python main.py input.wav -o output.wav
    python main.py input.wav -o output.wav --denoise
    python main.py input.wav -o output.wav --provider directml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from lavasr_core import LavaSROnnxRunner


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LavaSR ONNX speech enhancement (PyTorch-free)",
    )
    parser.add_argument("input", type=str, help="Input WAV/FLAC audio file")
    parser.add_argument("-o", "--output", type=str, default=None, help="Output WAV file path")
    parser.add_argument("--denoise", action="store_true", help="Enable denoising before enhancement")
    parser.add_argument(
        "--provider",
        type=str,
        default="auto",
        choices=["auto", "directml", "cuda", "cpu"],
        help="ONNX Runtime execution provider (default: auto)",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=".",
        help="Directory containing ONNX model files (default: current directory)",
    )
    parser.add_argument(
        "--cutoff",
        type=float,
        default=4000.0,
        help="Spectral merge cutoff frequency in Hz (default: 4000)",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    if args.output is None:
        output_path = input_path.with_stem(input_path.stem + "_enhanced").with_suffix(".wav")
        args.output = str(output_path)

    model_dir = Path(args.model_dir)
    print(f"Loading models from: {model_dir.resolve()}")

    try:
        runner = LavaSROnnxRunner(model_dir=model_dir, provider_hint=args.provider)
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Active providers: {runner.active_providers}")
    print(f"Input:   {input_path}")
    print(f"Output:  {args.output}")
    print(f"Denoise: {args.denoise}")

    t0 = time.perf_counter()
    result = runner.enhance_file(
        input_wav=str(input_path),
        output_wav=args.output,
        denoise=args.denoise,
        cutoff_hz=args.cutoff,
    )
    elapsed = time.perf_counter() - t0

    print(f"Done in {elapsed:.2f}s → {result}")


if __name__ == "__main__":
    main()
