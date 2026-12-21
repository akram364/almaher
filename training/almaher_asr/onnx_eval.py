"""Evaluate an exported streaming ONNX model chunk by chunk, exactly as the app runs it.

  python -m almaher_asr.onnx_eval --onnx export/almaher_stream.int8.onnx --manifest data/test.jsonl
Prints phoneme error rate, word reveal accuracy of the tracker and its reveal delay.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .export import run_onnx_stream
from .g2p import TOK2ID
from .tracker import StreamTracker
from .train import edit_distance, load_manifest, read_audio


def greedy_ids(lp):
    out, prev = [], -1
    for b in lp.argmax(-1):
        if b != prev and b != 0:
            out.append(int(b))
        prev = b
    return out


def main(argv=None):
    import onnxruntime as ort
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    meta = json.load(open(os.path.join(os.path.dirname(a.onnx), "almaher_stream.json")))
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"])
    errs = toks = words = words_ok = 0
    delays = []
    for r in load_manifest(a.manifest)[:a.limit]:
        x = read_audio(r["audio"])
        lp = run_onnx_stream(sess, x, meta)
        ref = [TOK2ID[t] for t in r["tokens"].split()]
        errs += edit_distance(ref, greedy_ids(lp))
        toks += len(ref)
        tr = StreamTracker(ref, r["word_of_token"])
        ev = tr.push(lp) + tr.finish()
        words += r["n_words"]
        words_ok += sum(e.ok for e in ev)
        # reveal delay: frame of the event minus the last frame where the word's last phoneme was argmax
        am = lp.argmax(-1)
        for e in ev:
            last_tok = ref[max(i for i, w in enumerate(r["word_of_token"]) if w == e.word)]
            hits = [t for t in range(min(len(am), e.frame + 1)) if am[t] == last_tok]
            if hits:
                delays.append((e.frame - hits[-1]) * meta["frame_ms"])
    print(json.dumps({"PER_%": round(100 * errs / max(1, toks), 2), "words": words,
                      "words_revealed_ok_%": round(100 * words_ok / max(1, words), 2),
                      "reveal_delay_after_last_phoneme_ms_p50": float(np.median(delays)) if delays else None,
                      "reveal_delay_p95_ms": float(np.percentile(delays, 95)) if delays else None}, indent=1))


if __name__ == "__main__":
    main()
