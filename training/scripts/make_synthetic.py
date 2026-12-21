"""Make fake 'recitations' (one tone per phoneme) to test the whole pipeline without real audio.

Each phoneme token gets its own pitch; long vowels last as many harakat as the madd
needs. A tiny model can learn this in minutes on CPU, which proves that data prep,
training, export, streaming, tracking and tajweed checks all fit together.
  python scripts/make_synthetic.py --out /tmp/syn --ayat 1:1-7 112:1-4 --reciters 3
"""
import argparse
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from almaher_asr.g2p import phonemize, TOK2ID, SHORT, LONG          # noqa: E402
from almaher_asr.quran_text import Quran                             # noqa: E402

SR = 16000


def synth(phones, haraka, rng, madd_scale=None):
    out = [np.zeros(int(0.2 * SR), np.float32)]
    k = 0
    while k < len(phones):
        p = phones[k]
        n = 1
        while k + n < len(phones) and phones[k + n].tok == p.tok and p.tok not in SHORT | LONG:
            n += 1                                          # geminate = one longer sound
        if p.tok in SHORT:
            dur = haraka
        elif p.tok in LONG:
            c = p.tags.get("counts", (2, 2))
            cnt = c[0] if c[0] == c[1] else (c[0] + c[1]) / 2
            if madd_scale and p.tags.get("madd") in madd_scale:
                cnt = madd_scale[p.tags["madd"]]
            dur = haraka * cnt
        else:
            dur = 0.075 * n * (1.6 if "ghunna" in p.tags else 1.0)
        dur *= rng.uniform(0.85, 1.15)
        dur = max(dur, 0.045)
        t = np.arange(int(dur * SR)) / SR
        f = 150 + 60 * TOK2ID[p.tok]
        y = 0.4 * np.sin(2 * np.pi * f * t) + 0.15 * np.sin(4 * np.pi * f * t)
        env = np.minimum(1, np.minimum(t / 0.01, (t[-1] - t + 1e-3) / 0.01)) if len(t) else t
        out.append((y * env).astype(np.float32))
        k += n
    out.append(np.zeros(int(0.2 * SR), np.float32))
    return np.concatenate(out)


def parse(spec):
    s, r = spec.split(":")
    a, b = (r.split("-") + [r])[:2]
    return [(int(s), x) for x in range(int(a), int(b) + 1)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ayat", nargs="+", default=["1:1-7", "112:1-4", "113:1-5", "114:1-6"])
    ap.add_argument("--reciters", type=int, default=3)
    ap.add_argument("--takes", type=int, default=4)
    a = ap.parse_args()
    q = Quran()
    rng = np.random.default_rng(0)
    ayat = [x for sp in a.ayat for x in parse(sp)]
    for r in range(a.reciters):
        for take in range(a.takes):
            d = os.path.join(a.out, f"rec{r}_t{take}")
            os.makedirs(d, exist_ok=True)
            for s, ay in ayat:
                haraka = rng.uniform(0.08, 0.16)
                x = synth(phonemize(q.words(s, ay)), haraka, rng)
                x += rng.standard_normal(len(x)).astype(np.float32) * 0.01
                sf.write(os.path.join(d, f"{s:03d}{ay:03d}.wav"), x, SR)
    print(len(ayat), "ayat x", a.reciters * a.takes, "takes ->", a.out)
