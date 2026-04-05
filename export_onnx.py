"""
Export LavaSR ONNX models from the PyTorch checkpoint.

Strategy:
  - All STFT / ISTFT / mel filterbank stays in NumPy (host-side DSP)
  - Only the pure neural layers are exported to ONNX
  - No torch.stft in any ONNX graph → DirectML / NPU compatible

Produces three ONNX files:
  1. backbone.onnx          — VocosBackbone (mel → hidden)
  2. spec_head.onnx         — ISTFTHead projection → (real, imag) complex spec
  3. denoiser_core.onnx     — ULUNAS core (spec RI → mask → enhanced spec RI)

Key design decisions:
  - Weights embedded in graph (no .data sidecar files) → 10% faster on DirectML
  - Denoiser uses fully static shapes [1,2,63,257] → 45% faster on DirectML
  - Legacy TorchScript ONNX exporter for onnxruntime-directml compatibility

Requirements:
  pip install torch huggingface_hub LavaSR onnxruntime

Usage:
  python export_onnx.py [--output-dir DIR] [--no-verify]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


# ── Wrapper modules for clean ONNX export ────────────────────────────


class BackboneExport(nn.Module):
    """VocosBackbone with named input/output."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """mel: [B, 80, T] → hidden: [B, T, 512]"""
        return self.backbone(mel)


class SpecHeadExport(nn.Module):
    """ISTFTHead projection — outputs (real, imag) complex spectrogram.

    Skips ISTFT waveform reconstruction (done in NumPy by the runner).
    """

    def __init__(self, head: nn.Module):
        super().__init__()
        self.out = head.out  # Linear(512, 2050)

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """hidden: [B, T, 512] → real [B, 1025, T], imag [B, 1025, T]"""
        x = self.out(hidden).transpose(1, 2)  # [B, 2050, T]
        mag, phase = x.chunk(2, dim=1)  # each [B, 1025, T]
        mag = torch.exp(mag)
        mag = torch.clamp(mag, max=1e2)
        real = mag * torch.cos(phase)
        imag = mag * torch.sin(phase)
        return real, imag


class DenoiserCoreExport(nn.Module):
    """ULUNAS denoiser core — takes STFT spec, returns enhanced spec.

    Excludes torch.stft/torch.istft (done in NumPy by the runner).
    Input/output: [B, 2, T, F] real-valued (real and imag stacked on dim=1).
    """

    def __init__(self, ulunas: nn.Module):
        super().__init__()
        self.erb = ulunas.erb
        self.encoder = ulunas.encoder
        self.dpgrnn = ulunas.dpgrnn
        self.decoder = ulunas.decoder

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        """spec: [B, 2, T, F] → enhanced: [B, 2, T, F]"""
        feat = torch.log10(torch.norm(spec, dim=1, keepdim=True).clamp(1e-12))
        feat = self.erb.bm(feat)  # ERB band mapping

        feat, en_outs = self.encoder(feat)
        feat = self.dpgrnn(feat)
        m_feat = self.decoder(feat, en_outs)

        m = self.erb.bs(m_feat)  # ERB band synthesis → mask
        return spec * m


# ── Export helpers ───────────────────────────────────────────────────


def _export_onnx(
    module: nn.Module,
    dummy_input: torch.Tensor | tuple[torch.Tensor, ...],
    output_path: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
    opset: int = 17,
) -> None:
    module.eval()
    export_kwargs: dict = dict(
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
    )
    try:
        # PyTorch >= 2.6: accept dynamo kwarg
        torch.onnx.export(module, dummy_input, str(output_path), dynamo=False, **export_kwargs)
    except TypeError:
        # Older PyTorch: no dynamo kwarg
        torch.onnx.export(module, dummy_input, str(output_path), **export_kwargs)
    size_kb = output_path.stat().st_size / 1024
    print(f"  Exported: {output_path.name} ({size_kb:.1f} KB)")

    data_file = Path(str(output_path) + ".data")
    if data_file.exists():
        data_kb = data_file.stat().st_size / 1024
        print(f"  External data: {data_file.name} ({data_kb:.1f} KB)")


def _validate_onnx(
    onnx_path: Path,
    module: nn.Module,
    dummy_input: torch.Tensor,
    input_name: str,
) -> float:
    """Run ONNX vs PyTorch and return max absolute error."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    with torch.no_grad():
        pt_out = module(dummy_input)

    np_input = dummy_input.numpy()
    onnx_outputs = sess.run(None, {input_name: np_input})

    if isinstance(pt_out, tuple):
        max_err = 0.0
        for i, pt_tensor in enumerate(pt_out):
            err = float(np.max(np.abs(pt_tensor.numpy() - onnx_outputs[i])))
            max_err = max(max_err, err)
        return max_err
    else:
        return float(np.max(np.abs(pt_out.numpy() - onnx_outputs[0])))


# ── Main export ─────────────────────────────────────────────────────


def export_all(output_dir: Path, verify: bool = True) -> dict[str, Path]:
    """Export all three models. Returns {name: path} dict."""
    from huggingface_hub import snapshot_download
    from LavaSR.model import LavaEnhance2

    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading PyTorch LavaSR model from HuggingFace...")
    model_path = snapshot_download("YatharthS/LavaSR")
    model = LavaEnhance2(model_path=model_path, device="cpu")
    vocos = model.bwe_model.bwe_model
    ulunas = model.denoiser_model.model

    results: dict[str, Path] = {}

    # ── 1. Backbone ──────────────────────────────────────────────
    print("\n[1/3] Exporting backbone (VocosBackbone)...")
    backbone_wrap = BackboneExport(vocos.backbone)
    backbone_wrap.eval()
    bb_path = output_dir / "backbone.onnx"
    bb_dummy = torch.randn(1, 80, 200)

    _export_onnx(
        backbone_wrap,
        bb_dummy,
        bb_path,
        input_names=["mel"],
        output_names=["hidden"],
        dynamic_axes={"mel": {0: "batch", 2: "frames"}, "hidden": {0: "batch", 1: "frames"}},
    )
    if verify:
        err = _validate_onnx(bb_path, backbone_wrap, bb_dummy, "mel")
        print(f"  Validation: max error = {err:.2e} {'PASS' if err < 1e-4 else 'FAIL'}")
    results["backbone"] = bb_path

    # ── 2. Spec head ─────────────────────────────────────────────
    print("\n[2/3] Exporting spec_head (ISTFTHead projection)...")
    head_wrap = SpecHeadExport(vocos.head)
    head_wrap.eval()
    head_path = output_dir / "spec_head.onnx"

    with torch.no_grad():
        hidden_dummy = backbone_wrap(bb_dummy)

    _export_onnx(
        head_wrap,
        hidden_dummy,
        head_path,
        input_names=["hidden"],
        output_names=["real", "imag"],
        dynamic_axes={
            "hidden": {0: "batch", 1: "frames"},
            "real": {0: "batch", 2: "frames"},
            "imag": {0: "batch", 2: "frames"},
        },
    )
    if verify:
        err = _validate_onnx(head_path, head_wrap, hidden_dummy, "hidden")
        print(f"  Validation: max error = {err:.2e} {'PASS' if err < 1e-3 else 'FAIL'}")
    results["spec_head"] = head_path

    # ── 3. Denoiser core ─────────────────────────────────────────
    print("\n[3/3] Exporting denoiser_core (ULUNAS without STFT)...")
    dn_wrap = DenoiserCoreExport(ulunas)
    dn_wrap.eval()
    dn_path = output_dir / "denoiser_core.onnx"
    dn_dummy = torch.randn(1, 2, 63, 257)

    _export_onnx(
        dn_wrap,
        dn_dummy,
        dn_path,
        input_names=["spec_ri"],
        output_names=["enhanced_ri"],
        dynamic_axes={},  # Fully static — enables DirectML graph optimization
    )
    if verify:
        err = _validate_onnx(dn_path, dn_wrap, dn_dummy, "spec_ri")
        print(f"  Validation: max error = {err:.2e} {'PASS' if err < 1e-4 else 'FAIL'}")
    results["denoiser_core"] = dn_path

    # Summary
    print("\n" + "=" * 60)
    print("Export complete!")
    for name, path in results.items():
        total = path.stat().st_size
        data = Path(str(path) + ".data")
        if data.exists():
            total += data.stat().st_size
        print(f"  {name}: {total / 1024:.1f} KB")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Export LavaSR ONNX models from PyTorch checkpoint")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./models"),
        help="Directory to write ONNX models (default: ./models)",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip ONNX vs PyTorch validation",
    )
    args = parser.parse_args()

    export_all(args.output_dir, verify=not args.no_verify)


if __name__ == "__main__":
    main()
