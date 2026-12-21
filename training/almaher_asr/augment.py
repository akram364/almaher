"""Cheap waveform augmentation so a model trained on studio reciters copes with phones."""
from __future__ import annotations

import glob
import os
import random
from typing import List, Optional

import numpy as np


def speed(x: np.ndarray, factor: float) -> np.ndarray:
    """Tempo+pitch change by resampling (like sox 'speed')."""
    n = int(len(x) / factor)
    if n < 2:
        return x
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def add_noise(x: np.ndarray, snr_db: float, noise: Optional[np.ndarray] = None) -> np.ndarray:
    if noise is None:
        noise = np.random.randn(len(x)).astype(np.float32)
        noise = np.cumsum(noise) * 0.02 + noise if random.random() < 0.5 else noise   # pink-ish / white
    if len(noise) < len(x):
        noise = np.tile(noise, len(x) // len(noise) + 1)
    st = random.randint(0, len(noise) - len(x))
    noise = noise[st:st + len(x)]
    px = np.mean(x ** 2) + 1e-9
    pn = np.mean(noise ** 2) + 1e-9
    return (x + noise * np.sqrt(px / (pn * 10 ** (snr_db / 10)))).astype(np.float32)


def reverb(x: np.ndarray, rt60: float, sr: int = 16000) -> np.ndarray:
    n = int(rt60 * sr)
    t = np.arange(n) / sr
    ir = np.random.randn(n).astype(np.float32) * np.exp(-6.9 * t / rt60)
    ir[0] = 1.0
    y = np.fft.irfft(np.fft.rfft(x, len(x) + n) * np.fft.rfft(ir, len(x) + n))[:len(x)]
    return (y / (np.max(np.abs(y)) + 1e-6) * np.max(np.abs(x))).astype(np.float32)


def phone_band(x: np.ndarray, sr: int = 16000) -> np.ndarray:
    lo, hi = random.uniform(80, 300), random.uniform(3400, 7000)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / sr)
    X[(f < lo) | (f > hi)] *= 0.05
    return np.fft.irfft(X, len(x)).astype(np.float32)


class Augmenter:
    def __init__(self, noise_dir: Optional[str] = None, p: float = 0.8):
        self.p = p
        self.noises: List[np.ndarray] = []
        if noise_dir and os.path.isdir(noise_dir):
            import soundfile as sf
            for fn in glob.glob(os.path.join(noise_dir, "**", "*.*"), recursive=True)[:400]:
                try:
                    y, sr = sf.read(fn, dtype="float32", always_2d=True)
                    if sr == 16000:
                        self.noises.append(y[:, 0])
                except Exception:          # noqa: BLE001
                    pass

    def speed_factor(self) -> float:
        return random.choice([0.9, 1.0, 1.0, 1.1]) if random.random() < self.p else 1.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if random.random() > self.p:
            return x
        if random.random() < 0.3:
            x = reverb(x, random.uniform(0.15, 0.6))
        if random.random() < 0.3:
            x = phone_band(x)
        if random.random() < 0.6:
            nz = random.choice(self.noises) if self.noises and random.random() < 0.7 else None
            x = add_noise(x, random.uniform(5, 30), nz)
        x = x * random.uniform(0.25, 1.5)
        return np.clip(x, -1, 1).astype(np.float32)
