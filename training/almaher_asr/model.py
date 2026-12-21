"""Small streaming Conformer-CTC for Quran phonemes.

* Front end (log-mel) is part of the model and written with plain matmuls, so the
  exported ONNX file takes raw 16 kHz audio on the phone / in the browser.
* The encoder sees each 160 ms chunk once: attention looks only at the current
  chunk and a limited left context, depthwise convolutions are causal.  The
  same weights run in two modes that give identical outputs:
    forward()        whole utterances with a chunk mask (training, evaluation)
    stream_step()    one chunk + caches (export, phone, browser)
* Outputs per 40 ms frame: CTC log-probabilities over g2p.VOCAB, and three
  tajweed logits (ghunna, qalqala, tafkhim) for the optional tajweed heads.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 16000
WIN = 400          # 25 ms
HOP = 160          # 10 ms
N_MELS = 80


@dataclass
class ModelConfig:
    vocab_size: int = 39
    d_model: int = 176
    n_layers: int = 14
    n_heads: int = 4
    ff_mult: int = 4
    conv_kernel: int = 15
    stack: int = 4               # mel frames per encoder frame (4 -> 40 ms)
    chunk_frames: int = 4        # encoder frames per streaming chunk (4 x 40 ms = 160 ms)
    left_frames: int = 64        # attention left context in encoder frames (2.56 s)
    dropout: float = 0.1
    n_tajweed: int = 3           # ghunna, qalqala, tafkhim

    @property
    def chunk_samples(self) -> int:
        return self.chunk_frames * self.stack * HOP

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------- front end
def _mel_matrix(n_fft_bins: int = WIN // 2 + 1, n_mels: int = N_MELS, fmin=20.0, fmax=7600.0):
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10 ** (m / 2595.0) - 1.0)
    freqs = np.linspace(0, SR / 2, n_fft_bins)
    mpts = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = mel2hz(mpts)
    fb = np.zeros((n_fft_bins, n_mels), dtype=np.float32)
    for m in range(n_mels):
        lo, ce, hi = hz[m], hz[m + 1], hz[m + 2]
        up = (freqs - lo) / (ce - lo)
        down = (hi - freqs) / (hi - ce)
        fb[:, m] = np.maximum(0, np.minimum(up, down))
    return fb


class LogMel(nn.Module):
    """Frames -> Hann -> real DFT (matmul) -> power -> mel -> log -> CMVN."""

    def __init__(self):
        super().__init__()
        n = np.arange(WIN)
        k = np.arange(WIN // 2 + 1)
        win = 0.5 - 0.5 * np.cos(2 * np.pi * n / WIN)
        ang = 2 * np.pi * np.outer(n, k) / WIN
        self.register_buffer("cos_m", torch.tensor(win[:, None] * np.cos(ang), dtype=torch.float32))
        self.register_buffer("sin_m", torch.tensor(win[:, None] * np.sin(ang), dtype=torch.float32))
        self.register_buffer("mel", torch.tensor(_mel_matrix()))
        self.register_buffer("mean", torch.zeros(N_MELS))
        self.register_buffer("istd", torch.ones(N_MELS))

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """audio [B, S] with S = WIN - HOP + k*HOP  ->  [B, k, N_MELS]"""
        n_frames = (audio.shape[1] - WIN) // HOP + 1
        idx = torch.arange(WIN, device=audio.device)[None, :] + HOP * torch.arange(n_frames, device=audio.device)[:, None]
        frames = audio[:, idx]                                   # [B, k, WIN]
        frames = frames - frames.mean(dim=-1, keepdim=True)
        re = frames @ self.cos_m
        im = frames @ self.sin_m
        power = re * re + im * im
        m = torch.log(power @ self.mel + 1e-6)
        return (m - self.mean) * self.istd


# ---------------------------------------------------------------- encoder
class FeedForward(nn.Module):
    def __init__(self, d, mult, p):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.l1 = nn.Linear(d, d * mult)
        self.l2 = nn.Linear(d * mult, d)
        self.drop = nn.Dropout(p)

    def forward(self, x):
        return self.drop(self.l2(self.drop(F.silu(self.l1(self.ln(x))))))


class ChunkAttention(nn.Module):
    def __init__(self, d, h, p):
        super().__init__()
        self.h, self.dk = h, d // h
        self.ln = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)
        self.drop = nn.Dropout(p)

    def _attend(self, q_in, kv_in, mask):
        B, Tq, D = q_in.shape
        Tk = kv_in.shape[1]
        q = self.q(q_in).view(B, Tq, self.h, self.dk).transpose(1, 2)
        k, v = self.kv(kv_in).chunk(2, dim=-1)
        k = k.reshape(B, Tk, self.h, self.dk).transpose(1, 2)
        v = v.reshape(B, Tk, self.h, self.dk).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.dk)
        att = att.masked_fill(~mask[:, None, :, :], -1e4)
        att = self.drop(torch.softmax(att, dim=-1))
        y = (att @ v).transpose(1, 2).reshape(B, Tq, D)
        return self.drop(self.o(y))

    def forward(self, x, mask):
        y = self.ln(x)
        return self._attend(y, y, mask)

    def step(self, x, cache, valid):
        """x [B,C,D] chunk, cache [B,L,D] previous LN'd inputs, valid [B,L+C] bool"""
        y = self.ln(x)
        kv = torch.cat([cache, y], dim=1)
        mask = valid[:, None, :].expand(-1, x.shape[1], -1)
        new_cache = kv[:, -cache.shape[1]:, :]
        return self._attend(y, kv, mask), new_cache


class CausalConv(nn.Module):
    def __init__(self, d, k, p):
        super().__init__()
        self.k = k
        self.ln = nn.LayerNorm(d)
        self.pw1 = nn.Linear(d, 2 * d)
        self.dw = nn.Conv1d(d, d, k, groups=d)
        self.ln2 = nn.LayerNorm(d)
        self.pw2 = nn.Linear(d, d)
        self.drop = nn.Dropout(p)

    def _pre(self, x):
        return F.glu(self.pw1(self.ln(x)), dim=-1)            # [B,T,D]

    def _post(self, y):
        return self.drop(self.pw2(F.silu(self.ln2(y))))

    def forward(self, x, pad_mask=None):
        y = self._pre(x)
        if pad_mask is not None:
            y = y.masked_fill(~pad_mask[..., None], 0.0)
        y = F.pad(y.transpose(1, 2), (self.k - 1, 0))
        y = self.dw(y).transpose(1, 2)
        return self._post(y)

    def step(self, x, cache):
        """cache [B,D,k-1]"""
        y = self._pre(x).transpose(1, 2)
        y = torch.cat([cache, y], dim=2)
        new_cache = y[:, :, -(self.k - 1):]
        y = self.dw(y).transpose(1, 2)
        return self._post(y), new_cache


class Block(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.ff1 = FeedForward(c.d_model, c.ff_mult, c.dropout)
        self.att = ChunkAttention(c.d_model, c.n_heads, c.dropout)
        self.conv = CausalConv(c.d_model, c.conv_kernel, c.dropout)
        self.ff2 = FeedForward(c.d_model, c.ff_mult, c.dropout)
        self.ln = nn.LayerNorm(c.d_model)

    def forward(self, x, att_mask, pad_mask):
        x = x + 0.5 * self.ff1(x)
        x = x + self.att(x, att_mask)
        x = x + self.conv(x, pad_mask)
        x = x + 0.5 * self.ff2(x)
        return self.ln(x)

    def step(self, x, att_cache, valid, conv_cache):
        x = x + 0.5 * self.ff1(x)
        a, att_cache = self.att.step(x, att_cache, valid)
        x = x + a
        cv, conv_cache = self.conv.step(x, conv_cache)
        x = x + cv
        x = x + 0.5 * self.ff2(x)
        return self.ln(x), att_cache, conv_cache


class RecitationModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.frontend = LogMel()
        self.inp = nn.Sequential(nn.Linear(N_MELS * cfg.stack, cfg.d_model), nn.LayerNorm(cfg.d_model),
                                 nn.Dropout(cfg.dropout))
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ctc = nn.Linear(cfg.d_model, cfg.vocab_size)
        self.tajweed = nn.Linear(cfg.d_model, cfg.n_tajweed)
        self.spec_augment = True

    # -------- helpers
    def pad_audio(self, audio: torch.Tensor) -> torch.Tensor:
        """Pad [B,S] so that it splits into whole chunks; prepend the zero cache."""
        cs = self.cfg.chunk_samples
        S = audio.shape[1]
        n = max(1, math.ceil(S / cs))
        audio = F.pad(audio, (WIN - HOP, n * cs - S))
        return audio

    def _stack(self, feats):
        B, T, M = feats.shape
        s = self.cfg.stack
        T2 = T // s
        return feats[:, :T2 * s].reshape(B, T2, M * s)

    def frames_for_samples(self, n_samples: torch.Tensor) -> torch.Tensor:
        return torch.clamp(torch.div(n_samples, self.cfg.stack * HOP, rounding_mode="floor"), min=1)

    def _spec_augment(self, f):
        B, T, M = f.shape
        for b in range(B):
            for _ in range(2):
                w = int(torch.randint(0, 12, (1,)))
                s = int(torch.randint(0, max(1, M - w), (1,)))
                f[b, :, s:s + w] = 0
            for _ in range(max(1, T // 120)):
                w = int(torch.randint(0, 20, (1,)))
                s = int(torch.randint(0, max(1, T - w), (1,)))
                f[b, s:s + w, :] = 0
        return f

    def chunk_mask(self, T: int, device) -> torch.Tensor:
        c, L = self.cfg.chunk_frames, self.cfg.left_frames
        t = torch.arange(T, device=device)
        chunk_end = (t // c + 1) * c                          # exclusive
        k = t[None, :]
        return (k < chunk_end[:, None]) & (k >= (chunk_end[:, None] - c - L))

    # -------- full utterance (training)
    def forward(self, audio: torch.Tensor, n_samples: Optional[torch.Tensor] = None):
        """audio [B,S] raw 16 kHz -> (log_probs [B,T,V], tajweed_logits [B,T,3], frame_lengths [B])"""
        B, S = audio.shape
        if n_samples is None:
            n_samples = torch.full((B,), S, dtype=torch.long, device=audio.device)
        x = self.frontend(self.pad_audio(audio))
        if self.training and self.spec_augment:
            x = self._spec_augment(x)
        x = self.inp(self._stack(x))
        T = x.shape[1]
        lengths = torch.clamp(torch.ceil(n_samples.float() / (self.cfg.stack * HOP)).long(), max=T)
        pad_mask = torch.arange(T, device=x.device)[None, :] < lengths[:, None]
        att = self.chunk_mask(T, x.device)[None, :, :] & pad_mask[:, None, :]
        for blk in self.blocks:
            x = blk(x, att, pad_mask)
        return F.log_softmax(self.ctc(x), dim=-1), self.tajweed(x), lengths

    # -------- streaming
    def init_state(self, batch: int = 1):
        c = self.cfg
        dev = self.ctc.weight.device
        return (torch.zeros(batch, WIN - HOP, device=dev),
                torch.zeros(c.n_layers, batch, c.left_frames, c.d_model, device=dev),
                torch.zeros(c.n_layers, batch, c.d_model, c.conv_kernel - 1, device=dev),
                torch.zeros(1, dtype=torch.long, device=dev))

    def stream_step(self, chunk, audio_cache, att_cache, conv_cache, offset):
        """chunk [B, chunk_samples]; returns log_probs [B,C,V], tajweed [B,C,3], new states."""
        c = self.cfg
        audio = torch.cat([audio_cache, chunk], dim=1)
        new_audio_cache = audio[:, -(WIN - HOP):]
        x = self.inp(self._stack(self.frontend(audio)))         # [B, C, D]
        C = x.shape[1]
        L = c.left_frames
        pos = torch.arange(L + C, device=x.device)
        valid = (pos >= (L - offset)).unsqueeze(0).expand(x.shape[0], -1)   # hide cache slots before the start
        new_att, new_conv = [], []
        for i, blk in enumerate(self.blocks):
            x, a, cv = blk.step(x, att_cache[i], valid, conv_cache[i])
            new_att.append(a)
            new_conv.append(cv)
        return (F.log_softmax(self.ctc(x), dim=-1), self.tajweed(x), new_audio_cache,
                torch.stack(new_att), torch.stack(new_conv), offset + C)


class StreamingWrapper(nn.Module):
    """What gets exported to ONNX: one chunk in, one chunk of outputs + caches out."""

    def __init__(self, m: RecitationModel):
        super().__init__()
        self.m = m

    def forward(self, chunk, audio_cache, att_cache, conv_cache, offset):
        return self.m.stream_step(chunk, audio_cache, att_cache, conv_cache, offset)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
