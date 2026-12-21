"""CTC forced alignment against the known ayah text + tajweed checks.

Works on the model's frame log-probabilities (from PyTorch or ONNX), so the
same code checks a recording offline and mirrors what the app does.

  python -m almaher_asr.align --model runs/v1/best.pt --audio my.wav --ayah 1:2
  python -m almaher_asr.align --model runs/v1/best.pt --manifest data/train.jsonl --labels data/tajweed_train.jsonl
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .g2p import Phone, TOK2ID, BASE_FOLD, SHORT, LONG, phonemize, VOCAB

FRAME_S = 0.04


@dataclass
class Seg:
    tok: str
    start: int          # first frame of the token's spike
    end: int            # first frame of the next token's spike (exclusive)
    score: float        # mean log-prob of the token's own frames
    phone: Phone = None
    center: float = 0.0  # middle of the spike


def forced_align(logp: np.ndarray, target: Sequence[int]) -> Tuple[List[Tuple[int, int, int]], float]:
    """Viterbi over the CTC topology. logp [T,V] (log-probs), target ids without blanks.
    Returns [(token_index, first_frame, last_frame)] and the path log-prob."""
    T = logp.shape[0]
    S = 2 * len(target) + 1
    ext = np.zeros(S, dtype=np.int64)
    ext[1::2] = target
    NEG = -1e30
    delta = np.full(S, NEG)
    back = np.zeros((T, S), dtype=np.int8)       # 0 stay, 1 from s-1, 2 from s-2
    delta[0] = logp[0, 0]
    if S > 1:
        delta[1] = logp[0, ext[1]]
    skip_ok = np.zeros(S, dtype=bool)
    skip_ok[3::2] = True          # also between the two copies of a geminate (see tracker.py)
    for t in range(1, T):
        prev1 = np.concatenate([[NEG], delta[:-1]])
        prev2 = np.concatenate([[NEG, NEG], delta[:-2]])
        prev2 = np.where(skip_ok, prev2, NEG)
        stack = np.stack([delta, prev1, prev2])
        arg = stack.argmax(0)
        delta = stack.max(0) + logp[t, ext]
        back[t] = arg
    end = S - 1 if S == 1 or delta[S - 1] >= delta[S - 2] else S - 2
    score = float(delta[end])
    path = np.zeros(T, dtype=np.int64)
    s = end
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    spans: Dict[int, List[int]] = {}
    for t, s in enumerate(path):
        if s % 2 == 1:
            k = s // 2
            spans.setdefault(k, [t, t])[1] = t
    return [(k, v[0], v[1]) for k, v in sorted(spans.items())], score


def segments(logp: np.ndarray, phones: List[Phone], level: str = "tajweed") -> Tuple[List[Seg], float]:
    toks = [BASE_FOLD.get(p.tok, p.tok) if level == "base" else p.tok for p in phones]
    ids = [TOK2ID[t] for t in toks]
    spans, score = forced_align(logp, ids)
    T = logp.shape[0]
    segs = []
    for j, (k, a, b) in enumerate(spans):
        nxt = spans[j + 1][1] if j + 1 < len(spans) else min(T, b + 1 + 2)
        sc = float(np.mean(logp[a:b + 1, ids[k]]))
        segs.append(Seg(toks[k], a, max(b + 1, nxt), sc, phones[k], (a + b) / 2.0))
    return segs, score


def neighbour_span(segs: List[Seg], k: int) -> Optional[float]:
    """Frames from the previous token's spike to the next token's spike.
    CTC spikes are short, so a sound's length is best read from the spikes around it:
    for a vowel between two consonants this is  C/2 + V + C/2."""
    if k == 0 or k + 1 >= len(segs):
        return None
    return segs[k + 1].center - segs[k - 1].center


# ------------------------------------------------------------------ tajweed
@dataclass
class Finding:
    kind: str               # madd_short, madd_long, ghunna_short, word_unclear, ...
    word: int               # word index inside the ayah
    detail: str
    value: float = 0.0
    expected: Tuple[float, float] = (0, 0)


@dataclass
class Report:
    harakah_s: float
    findings: List[Finding] = field(default_factory=list)
    word_scores: List[float] = field(default_factory=list)


def pace(segs: List[Seg]) -> Tuple[float, float]:
    """Returns (haraka_frames, consonant_frames) of this recitation.
    consonant: median spike-to-spike span around a sakin consonant between consonants (~2 C)
    haraka: median span around a short vowel (~C + V) minus C."""
    cons = [neighbour_span(segs, k) for k, s in enumerate(segs)
            if s.tok not in SHORT | LONG and 0 < k < len(segs) - 1
            and segs[k - 1].tok not in SHORT | LONG and segs[k + 1].tok not in SHORT | LONG
            and segs[k - 1].tok != s.tok and segs[k + 1].tok != s.tok]
    shorts = [neighbour_span(segs, k) for k, s in enumerate(segs) if s.tok in SHORT
              and 0 < k < len(segs) - 1 and segs[k + 1].tok not in SHORT | LONG]
    c = float(np.median([x for x in cons if x])) / 2 if any(cons) else 1.5
    v = float(np.median([x for x in shorts if x])) - c if any(shorts) else 3.0
    return max(v, 1.0), c


def harakah_unit(segs: List[Seg]) -> float:
    """Pace: length of one haraka in seconds for this recitation."""
    return pace(segs)[0] * FRAME_S


def check(logp: np.ndarray, phones: List[Phone], n_words: int, level: str = "tajweed",
          tajweed_logits: Optional[np.ndarray] = None, short_ratio: float = 0.67, long_ratio: float = 1.5,
          word_threshold: float = -2.5) -> Report:
    segs, _ = segments(logp, phones, level)
    unit_f, cons_f = pace(segs)
    unit = unit_f * FRAME_S
    rep = Report(harakah_s=unit)
    greedy_best = logp.max(-1)
    for w in range(n_words):
        ws = [s for s in segs if s.phone.word == w]
        if not ws:
            rep.word_scores.append(float("-inf"))
            continue
        a, b = ws[0].start, ws[-1].end
        # goodness of pronunciation: forced path vs best free frame scores in the word
        forced = np.mean([s.score for s in ws])
        free = float(np.mean(greedy_best[a:b])) if b > a else 0.0
        gop = forced - free
        rep.word_scores.append(gop)
        if gop < word_threshold:
            rep.findings.append(Finding("word_unclear", w, "الكلمة مختلفة أو غير واضحة", gop))
    for k, s in enumerate(segs):
        tg = s.phone.tags
        span = neighbour_span(segs, k)
        dur = (span - cons_f) / unit_f if span is not None else None
        if "madd" in tg and s.tok in LONG and dur is not None:
            lo, hi = tg["counts"]
            if dur < lo * short_ratio:
                rep.findings.append(Finding("madd_short", s.phone.word, f"مد {tg['madd']} قصير", dur, (lo, hi)))
            elif dur > hi * long_ratio + 1:
                rep.findings.append(Finding("madd_long", s.phone.word, f"مد {tg['madd']} أطول من اللازم", dur, (lo, hi)))
        if tg.get("ghunna") in ("mushaddad", "idgham", "ikhfa", "iqlab", "ikhfa_shafawi"):
            nx = segs[k + 1] if k + 1 < len(segs) else None
            if nx is not None and nx.tok == s.tok and nx.phone.tags.get("ghunna") == tg.get("ghunna"):
                continue                       # first half of a geminate: judged with the second half
            pv = segs[k - 1] if k > 0 else None
            gem = pv is not None and pv.tok == s.tok and pv.phone.tags.get("ghunna") == tg.get("ghunna")
            start = pv.start if gem else s.start
            if k + 1 < len(segs) and k - (2 if gem else 1) >= 0:
                g = (segs[k + 1].center - segs[k - (2 if gem else 1)].center - 2 * cons_f) / unit_f
            else:
                g = 2.0
            if g < 1.2:
                rep.findings.append(Finding("ghunna_short", s.phone.word, "غنة ناقصة", g, (2, 2)))
            if tajweed_logits is not None:
                p = 1 / (1 + np.exp(-tajweed_logits[start:s.end, 0].mean()))
                if p < 0.3:
                    rep.findings.append(Finding("ghunna_missing", s.phone.word, "الغنة غير ظاهرة", float(p)))
        if tajweed_logits is not None and "qalqala" in tg:
            p = 1 / (1 + np.exp(-tajweed_logits[s.start:s.end + 1, 1].max()))
            if p < 0.3:
                rep.findings.append(Finding("qalqala_missing", s.phone.word, "القلقلة غير ظاهرة", float(p)))
        if tajweed_logits is not None and tg.get("heavy") and s.tok not in SHORT | LONG:
            p = 1 / (1 + np.exp(-tajweed_logits[s.start:s.end, 2].mean()))
            if p < 0.3:
                rep.findings.append(Finding("tafkhim_missing", s.phone.word, "الحرف مرقق والمفروض مفخم", float(p)))
    return rep


def tajweed_frame_labels(logp: np.ndarray, phones: List[Phone], level="tajweed") -> np.ndarray:
    """Frame labels [T,3] (ghunna, qalqala, tafkhim) from a forced alignment; -1 = ignore."""
    segs, _ = segments(logp, phones, level)
    T = logp.shape[0]
    lab = -np.ones((T, 3), dtype=np.float32)
    for k, s in enumerate(segs):
        tg = s.phone.tags
        sl = slice(s.start, s.end)
        if s.tok in ("n", "m", "N"):
            lab[sl, 0] = 1.0 if "ghunna" in tg else (0.0 if tg.get("sakin") else -1)
        if tg.get("sakin") and s.tok not in SHORT | LONG:
            lab[s.start:min(T, s.end + 1), 1] = 1.0 if "qalqala" in tg else 0.0
        if s.tok not in SHORT | LONG:
            nxt = segs[k + 1] if k + 1 < len(segs) else None
            span = slice(s.start, nxt.end if (nxt is not None and nxt.tok in SHORT | LONG) else s.end)
            lab[span, 2] = 1.0 if tg.get("heavy") else 0.0
    return lab


# ------------------------------------------------------------------ CLI
def _logits_for(model, audio):
    import torch
    with torch.no_grad():
        lp, tj, L = model(torch.from_numpy(audio)[None])
    n = int(L[0])
    return lp[0, :n].numpy(), tj[0, :n].numpy()


def main(argv=None):
    from .quran_text import Quran
    from .train import load_checkpoint, read_audio, load_manifest
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--audio")
    ap.add_argument("--ayah", help="S:A")
    ap.add_argument("--manifest")
    ap.add_argument("--labels", help="write tajweed frame labels for --manifest here")
    a = ap.parse_args(argv)
    model, ck = load_checkpoint(a.model)
    model.eval()
    level = ck.get("level", "tajweed")
    if a.audio:
        s, ay = map(int, a.ayah.split(":"))
        q = Quran()
        words = q.words(s, ay)
        lp, tj = _logits_for(model, read_audio(a.audio))
        rep = check(lp, phonemize(words), len(words), level, tj)
        print(f"haraka = {rep.harakah_s * 1000:.0f} ms")
        for f in rep.findings:
            print(f"{words[f.word]}: {f.detail} ({f.value:.2f}, expected {f.expected})")
        if not rep.findings:
            print("لا ملاحظات")
    if a.manifest and a.labels:
        q = Quran()
        with open(a.labels, "w", encoding="utf-8") as out:
            for r in load_manifest(a.manifest):
                lp, _ = _logits_for(model, read_audio(r["audio"]))
                ph = phonemize(q.words(r["s"], r["a"]))
                lab = tajweed_frame_labels(lp, ph, level)
                out.write(json.dumps({"audio": r["audio"], "labels": lab.tolist()}) + "\n")


if __name__ == "__main__":
    main()
