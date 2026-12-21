"""Latency benchmark for the streaming ONNX model (+ tracker), as the app would run it.

  python -m almaher_asr.bench --onnx export/almaher_stream.int8.onnx --threads 1 2
  python -m almaher_asr.bench --random-preset small        # before training: same speed, random weights

Reports per-chunk compute time and the expected delay from the end of a word to its reveal:
  wait for the chunk to fill (0..chunk, avg chunk/2) + model compute + tracker + 1 frame of CTC decision.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time

import numpy as np


def bench(onnx_path: str, threads: int, n_chunks: int = 300, page_tokens: int = 700):
    import onnxruntime as ort
    from .tracker import StreamTracker
    meta = json.load(open(os.path.join(os.path.dirname(onnx_path), "almaher_stream.json")))
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
    cs = meta["chunk_samples"]
    feeds = {"audio_cache": np.zeros((1, meta["audio_cache"]), np.float32),
             "att_cache": np.zeros((meta["n_layers"], 1, meta["left_frames"], meta["d_model"]), np.float32),
             "conv_cache": np.zeros((meta["n_layers"], 1, meta["d_model"], meta["conv_cache"]), np.float32),
             "offset": np.zeros((1,), np.int64)}
    rng = np.random.default_rng(0)
    toks = rng.integers(1, len(meta["vocab"]), page_tokens).tolist()
    words = sorted(rng.integers(0, page_tokens // 6, page_tokens).tolist())
    tr = StreamTracker(toks, words)
    tm, tt = [], []
    for i in range(n_chunks + 10):
        feeds["chunk"] = (rng.standard_normal((1, cs)) * 0.05).astype(np.float32)
        t0 = time.perf_counter()
        lp, tj, ac, at, cv, off = sess.run(None, feeds)
        t1 = time.perf_counter()
        tr.push(lp[0])
        t2 = time.perf_counter()
        feeds.update(audio_cache=ac, att_cache=at, conv_cache=cv, offset=off)
        if i >= 10:
            tm.append((t1 - t0) * 1000)
            tt.append((t2 - t1) * 1000)
    chunk_ms = cs / meta["sample_rate"] * 1000
    p50, p95 = float(np.median(tm)), float(np.percentile(tm, 95))
    return {"onnx": os.path.basename(onnx_path), "threads": threads, "chunk_ms": chunk_ms,
            "model_ms_p50": round(p50, 2), "model_ms_p95": round(p95, 2),
            "tracker_ms_p50 (python)": round(float(np.median(tt)), 2),
            "real_time_factor": round(p50 / chunk_ms, 3),
            "reveal_delay_ms_avg": round(chunk_ms / 2 + p50 + meta["frame_ms"], 1),
            "reveal_delay_ms_worst": round(chunk_ms + p95 + meta["frame_ms"], 1),
            "size_mb": round(os.path.getsize(onnx_path) / 1e6, 2)}


def random_export(preset: str) -> str:
    import torch
    from .export import export
    from .g2p import VOCAB
    from .model import ModelConfig, RecitationModel
    from .train import PRESETS
    d = tempfile.mkdtemp(prefix=f"bench_{preset}_")
    m = RecitationModel(ModelConfig(vocab_size=len(VOCAB), **PRESETS[preset]))
    ck = os.path.join(d, "random.pt")
    torch.save({"model": m.state_dict(), "config": m.cfg.to_dict(), "vocab": VOCAB, "level": "tajweed"}, ck)
    export(ck, d, check=False)
    return os.path.join(d, "almaher_stream.int8.onnx")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", nargs="*", default=[])
    ap.add_argument("--random-preset", nargs="*", default=[])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--chunks", type=int, default=300)
    a = ap.parse_args(argv)
    paths = list(a.onnx)
    for p in a.random_preset:
        q8 = random_export(p)
        paths += [q8, q8.replace(".int8.onnx", ".onnx")]
    for p in paths:
        for t in a.threads:
            print(json.dumps(bench(p, t, a.chunks)))


if __name__ == "__main__":
    main()
