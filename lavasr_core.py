"""
LavaSR ONNX Runtime — PyTorch-free speech enhancement.

Runs the LavaSR speech enhancement pipeline using ONNX Runtime for neural
inference and NumPy/SciPy for all spectral DSP (STFT, ISTFT, mel filterbank,
resampling, spectral merge).

Key differences from Topping1/LavaSR-ONNX:
  - Model weights are embedded in the ONNX graph (no .data sidecar files)
  - Denoiser uses fully static shapes [1,2,63,257] for 45% faster DirectML
  - Export script included (see export_onnx.py)

Original LavaSR: https://github.com/ysharma3501/LavaSR
Topping1 runtime: https://github.com/Topping1/LavaSR-ONNX
"""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy import signal

# ── Model filenames ──────────────────────────────────────────────────
MODEL_FILES = {
    "backbone": "backbone.onnx",
    "head": "spec_head.onnx",
    "denoiser": "denoiser_core.onnx",
}
REQUIRED_FILES = (MODEL_FILES["backbone"], MODEL_FILES["head"])
OPTIONAL_DENOISER = MODEL_FILES["denoiser"]

# ── Audio constants ──────────────────────────────────────────────────
ENHANCER_SAMPLE_RATE = 44100
OUTPUT_SAMPLE_RATE = 48000
ENHANCER_N_FFT = 2048
ENHANCER_HOP = 512
ENHANCER_MELS = 80
DENOISER_N_FFT = 512
DENOISER_HOP = 256
DENOISER_CHUNK_FRAMES = 63


class LavaSROnnxRunner:
    """ONNX Runtime LavaSR inference with host-side DSP."""

    def __init__(self, model_dir: str | Path, provider_hint: str = "auto"):
        self.model_dir = Path(model_dir)
        self.provider_hint = provider_hint.lower()

        # Validate required models exist
        missing = [f for f in REQUIRED_FILES if not (self.model_dir / f).exists()]
        if missing:
            raise RuntimeError(
                f"Missing required model files in {self.model_dir}: {missing}"
            )

        providers = self._select_providers(self.provider_hint)

        self._backbone_session = ort.InferenceSession(
            str(self.model_dir / MODEL_FILES["backbone"]),
            providers=providers,
        )
        self._head_session = ort.InferenceSession(
            str(self.model_dir / MODEL_FILES["head"]),
            providers=providers,
        )

        denoiser_path = self.model_dir / MODEL_FILES["denoiser"]
        self._denoiser_session = None
        if denoiser_path.exists():
            self._denoiser_session = ort.InferenceSession(
                str(denoiser_path),
                providers=providers,
            )

        self.active_providers = self._backbone_session.get_providers()
        self._mel_filter = _build_mel_filterbank(
            sample_rate=ENHANCER_SAMPLE_RATE,
            n_fft=ENHANCER_N_FFT,
            n_mels=ENHANCER_MELS,
            fmin=0.0,
            fmax=8000.0,
        )

    def enhance_file(
        self,
        input_wav: str,
        output_wav: Optional[str] = None,
        denoise: bool = False,
        cutoff_hz: float = 4000.0,
    ) -> str:
        """Enhance a WAV file. Returns path to the output file."""
        wave16, _ = _load_mono_audio(input_wav, target_sr=16000)

        if denoise and self._denoiser_session is not None:
            wave16 = self._run_denoiser(wave16)

        original_enhancer = _resample(wave16, src_sr=16000, dst_sr=ENHANCER_SAMPLE_RATE)
        enhanced = self._run_enhancer(original_enhancer)
        merged = _spectral_merge(
            original=original_enhancer,
            enhanced=enhanced,
            sample_rate=ENHANCER_SAMPLE_RATE,
            cutoff_hz=cutoff_hz,
            transition_bins=1024,
        )

        if ENHANCER_SAMPLE_RATE != OUTPUT_SAMPLE_RATE:
            merged = _resample(merged, src_sr=ENHANCER_SAMPLE_RATE, dst_sr=OUTPUT_SAMPLE_RATE)

        merged = np.clip(merged, -1.0, 1.0).astype(np.float32)

        if output_wav is None:
            fd, output_wav = tempfile.mkstemp(prefix="lavasr_onnx_", suffix=".wav")
            os.close(fd)

        sf.write(output_wav, merged, OUTPUT_SAMPLE_RATE)
        return output_wav

    def enhance_array(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16000,
        denoise: bool = False,
        cutoff_hz: float = 4000.0,
    ) -> tuple[np.ndarray, int]:
        """Enhance a numpy waveform. Returns (output_array, output_sr)."""
        if sample_rate != 16000:
            waveform = _resample(waveform, src_sr=sample_rate, dst_sr=16000)

        if denoise and self._denoiser_session is not None:
            waveform = self._run_denoiser(waveform)

        original_enhancer = _resample(waveform, src_sr=16000, dst_sr=ENHANCER_SAMPLE_RATE)
        enhanced = self._run_enhancer(original_enhancer)
        merged = _spectral_merge(
            original=original_enhancer,
            enhanced=enhanced,
            sample_rate=ENHANCER_SAMPLE_RATE,
            cutoff_hz=cutoff_hz,
            transition_bins=1024,
        )

        if ENHANCER_SAMPLE_RATE != OUTPUT_SAMPLE_RATE:
            merged = _resample(merged, src_sr=ENHANCER_SAMPLE_RATE, dst_sr=OUTPUT_SAMPLE_RATE)

        merged = np.clip(merged, -1.0, 1.0).astype(np.float32)
        return merged, OUTPUT_SAMPLE_RATE

    # ── Neural inference ─────────────────────────────────────────────

    def _run_enhancer(self, waveform: np.ndarray) -> np.ndarray:
        spec = _stft_complex(waveform, ENHANCER_SAMPLE_RATE, ENHANCER_N_FFT, ENHANCER_HOP)
        mag = np.abs(spec).astype(np.float32)
        mel = np.matmul(self._mel_filter, mag)
        mel = np.log(np.maximum(mel, 1e-5)).astype(np.float32)
        mel = mel[None, :, :]  # [1, 80, T]

        hidden = self._run_session_with_fallback(self._backbone_session, mel)

        # Spec head — may have two separate outputs (real, imag)
        input_name = self._head_session.get_inputs()[0].name
        head_outputs = self._head_session.run(
            None, {input_name: hidden.astype(np.float32, copy=False)}
        )
        if len(head_outputs) >= 2:
            real = head_outputs[0][0]  # [F, T]
            imag = head_outputs[1][0]
            complex_spec = (real + 1j * imag).astype(np.complex64)
        else:
            complex_spec = _decode_complex_spec(head_outputs[0], freq_bins=spec.shape[0])

        restored = _istft_complex(
            complex_spec, ENHANCER_SAMPLE_RATE, ENHANCER_N_FFT, ENHANCER_HOP,
            target_len=waveform.shape[0],
        )
        return restored

    def _run_denoiser(self, waveform: np.ndarray) -> np.ndarray:
        spec = _stft_complex(waveform, 16000, DENOISER_N_FFT, DENOISER_HOP)
        ri = np.stack([spec.real, spec.imag], axis=0).transpose(0, 2, 1)
        denoise_in = ri[None, :, :, :].astype(np.float32)  # [1, 2, T, F]

        chunks_out = np.zeros_like(denoise_in, dtype=np.float32)
        weights = np.zeros((denoise_in.shape[2],), dtype=np.float32)
        window = np.hanning(DENOISER_CHUNK_FRAMES).astype(np.float32)

        stride = max(1, DENOISER_CHUNK_FRAMES // 2)
        frame_count = denoise_in.shape[2]

        for start in range(0, frame_count, stride):
            end = min(start + DENOISER_CHUNK_FRAMES, frame_count)
            valid = end - start
            chunk = denoise_in[:, :, start:end, :]
            if valid < DENOISER_CHUNK_FRAMES:
                pad = ((0, 0), (0, 0), (0, DENOISER_CHUNK_FRAMES - valid), (0, 0))
                chunk = np.pad(chunk, pad, mode="constant")

            out = self._run_session_with_fallback(self._denoiser_session, chunk)
            out_valid = out[:, :, :valid, :]

            chunk_w = window[:valid][None, None, :, None]
            chunks_out[:, :, start:end, :] += out_valid * chunk_w
            weights[start:end] += window[:valid]

            if end >= frame_count:
                break

        weights = np.maximum(weights, 1e-6)
        chunks_out = chunks_out / weights[None, None, :, None]

        spec_out = chunks_out[0, 0] + 1j * chunks_out[0, 1]
        spec_out = spec_out.T.astype(np.complex64)

        return _istft_complex(
            spec_out, 16000, DENOISER_N_FFT, DENOISER_HOP,
            target_len=waveform.shape[0],
        )

    @staticmethod
    def _run_session_with_fallback(
        session: ort.InferenceSession, tensor: np.ndarray
    ) -> np.ndarray:
        input_name = session.get_inputs()[0].name

        def _run(x: np.ndarray) -> np.ndarray:
            return session.run(None, {input_name: x.astype(np.float32, copy=False)})[0]

        try:
            return _run(tensor)
        except Exception:
            if tensor.ndim == 3:
                return _run(np.transpose(tensor, (0, 2, 1)))
            raise

    @staticmethod
    def _select_providers(hint: str) -> list[str]:
        available = set(ort.get_available_providers())

        if hint == "directml":
            if "DmlExecutionProvider" not in available:
                raise RuntimeError("DirectML provider not available in onnxruntime")
            return ["DmlExecutionProvider", "CPUExecutionProvider"]

        if hint == "cuda":
            if "CUDAExecutionProvider" not in available:
                raise RuntimeError("CUDA provider not available in onnxruntime")
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        if hint == "cpu":
            return ["CPUExecutionProvider"]

        # Auto: prefer DirectML → CUDA → CPU
        providers: list[str] = []
        if "DmlExecutionProvider" in available:
            providers.append("DmlExecutionProvider")
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")
        return providers


# ── Host-side DSP (pure NumPy/SciPy) ────────────────────────────────


def _load_mono_audio(path: str, target_sr: int) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != target_sr:
        audio = _resample(audio, src_sr=sr, dst_sr=target_sr)
    return audio.astype(np.float32), target_sr


def _resample(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return audio.astype(np.float32, copy=False)
    gcd = math.gcd(int(src_sr), int(dst_sr))
    up = dst_sr // gcd
    down = src_sr // gcd
    return signal.resample_poly(audio, up=up, down=down).astype(np.float32)


def _stft_complex(
    wave: np.ndarray, sample_rate: int, n_fft: int, hop: int
) -> np.ndarray:
    _, _, spec = signal.stft(
        wave,
        fs=sample_rate,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        nfft=n_fft,
        boundary="zeros",
        padded=True,
        return_onesided=True,
    )
    return spec.astype(np.complex64)


def _istft_complex(
    spec: np.ndarray,
    sample_rate: int,
    n_fft: int,
    hop: int,
    target_len: Optional[int] = None,
) -> np.ndarray:
    _, wav = signal.istft(
        spec,
        fs=sample_rate,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        nfft=n_fft,
        input_onesided=True,
        boundary=True,
    )
    wav = np.real(wav).astype(np.float32)
    if target_len is not None:
        if wav.shape[0] > target_len:
            wav = wav[:target_len]
        elif wav.shape[0] < target_len:
            wav = np.pad(wav, (0, target_len - wav.shape[0]), mode="constant")
    return wav


def _hz_to_mel_slaney(freq_hz: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    mel = np.empty_like(freq_hz, dtype=np.float64)
    linear = freq_hz < min_log_hz
    mel[linear] = freq_hz[linear] / f_sp
    mel[~linear] = min_log_mel + np.log(freq_hz[~linear] / min_log_hz) / logstep
    return mel


def _mel_to_hz_slaney(mel: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    hz = np.empty_like(mel, dtype=np.float64)
    linear = mel < min_log_mel
    hz[linear] = mel[linear] * f_sp
    hz[~linear] = min_log_hz * np.exp(logstep * (mel[~linear] - min_log_mel))
    return hz


def _build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    fmin: float,
    fmax: float,
) -> np.ndarray:
    if fmax <= fmin:
        raise ValueError("fmax must be greater than fmin")

    fft_freqs = np.linspace(0.0, sample_rate / 2.0, (n_fft // 2) + 1)

    mel_edges = np.linspace(
        _hz_to_mel_slaney(np.array([fmin]))[0],
        _hz_to_mel_slaney(np.array([fmax]))[0],
        n_mels + 2,
    )
    hz_edges = _mel_to_hz_slaney(mel_edges)

    fb = np.zeros((n_mels, fft_freqs.shape[0]), dtype=np.float32)

    for m in range(n_mels):
        left = hz_edges[m]
        center = hz_edges[m + 1]
        right = hz_edges[m + 2]

        if center <= left or right <= center:
            continue

        up = (fft_freqs - left) / (center - left)
        down = (right - fft_freqs) / (right - center)
        fb[m] = np.maximum(0.0, np.minimum(up, down))

        # Slaney-style area normalization
        enorm = 2.0 / max(1e-8, right - left)
        fb[m] *= float(enorm)

    return fb


def _decode_complex_spec(output: np.ndarray, freq_bins: int) -> np.ndarray:
    arr = np.asarray(output)

    if np.iscomplexobj(arr):
        if arr.ndim == 3 and arr.shape[0] == 1:
            return arr[0]
        if arr.ndim == 2:
            return arr

    if arr.ndim == 4 and arr.shape[-1] == 2:
        if arr.shape[2] == freq_bins:
            real = arr[0, :, :, 0].T
            imag = arr[0, :, :, 1].T
        elif arr.shape[1] == freq_bins:
            real = arr[0, :, :, 0]
            imag = arr[0, :, :, 1]
        else:
            raise RuntimeError(f"Unexpected spec head output shape: {arr.shape}")
        return (real + 1j * imag).astype(np.complex64)

    if arr.ndim == 3:
        if arr.shape[-1] == freq_bins * 2:
            packed = arr[0]
        elif arr.shape[1] == freq_bins * 2:
            packed = arr[0].T
        else:
            raise RuntimeError(f"Unexpected spec head output shape: {arr.shape}")

        real = packed[:, :freq_bins]
        imag = packed[:, freq_bins : freq_bins * 2]
        return (real + 1j * imag).T.astype(np.complex64)

    raise RuntimeError(f"Unsupported spec head output shape: {arr.shape}")


def _spectral_merge(
    original: np.ndarray,
    enhanced: np.ndarray,
    sample_rate: int,
    cutoff_hz: float,
    transition_bins: int,
) -> np.ndarray:
    n = min(original.shape[0], enhanced.shape[0])
    if n <= 0:
        return enhanced

    original = original[:n]
    enhanced = enhanced[:n]

    spec_orig = np.fft.rfft(original)
    spec_enh = np.fft.rfft(enhanced)

    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    cutoff_bin = int(np.argmin(np.abs(freqs - cutoff_hz)))

    half = max(1, transition_bins // 2)
    start = max(0, cutoff_bin - half)
    end = min(spec_orig.shape[0] - 1, cutoff_bin + half)

    mask = np.zeros(spec_orig.shape[0], dtype=np.float32)
    if start > 0:
        mask[:start] = 1.0

    if end > start:
        t = np.linspace(1.0, 0.0, end - start + 1, dtype=np.float32)
        smooth = 3.0 * (t**2) - 2.0 * (t**3)
        mask[start : end + 1] = smooth

    merged = spec_enh + (spec_orig - spec_enh) * mask
    wave = np.fft.irfft(merged, n=n)
    return wave.astype(np.float32)
