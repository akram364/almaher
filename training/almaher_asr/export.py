"""Export a checkpoint to a streaming ONNX model (+ INT8) and check it against PyTorch.

  python -m almaher_asr.export --ckpt runs/v1/best.pt --out export/

Writes  almaher_stream.onnx (fp32), almaher_stream.int8.onnx, almaher_stream.json (meta).
ONNX inputs  : chunk[1,chunk_samples] f32, audio_cache[1,240] f32,
               att_cache[L,1,left,D] f32, conv_cache[L,1,D,K-1] f32, offset[1] i64
ONNX outputs : logprobs[1,C,V], tajweed[1,C,3], audio_cache_out, att_cache_out, conv_cache_out, offset_out
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from .g2p import VOCAB
from .model import StreamingWrapper, WIN, HOP, SR
from .train import load_checkpoint

IN_NAMES = ["chunk", "audio_cache", "att_cache", "conv_cache", "offset"]
OUT_NAMES = ["logprobs", "tajweed", "audio_cache_out", "att_cache_out", "conv_cache_out", "offset_out"]


def export(ckpt: str, out: str, opset: int = 17, quantize: bool = True, check: bool = True) -> dict:
    os.makedirs(out, exist_ok=True)
    model, ck = load_checkpoint(ckpt)
    model.eval()
    cfg = model.cfg
    wrap = StreamingWrapper(model).eval()
    state = model.init_state()
    chunk = torch.zeros(1, cfg.chunk_samples)
    fp32 = os.path.join(out, "almaher_stream.onnx")
    torch.onnx.export(wrap, (chunk, *state), fp32, input_names=IN_NAMES, output_names=OUT_NAMES,
                      opset_version=opset, dynamo=False, do_constant_folding=True)
    files = {"fp32": fp32}
    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        q8 = os.path.join(out, "almaher_stream.int8.onnx")
        import onnx
        g = onnx.load(fp32).graph
        inits = {i.name for i in g.initializer}
        # only weight matmuls of the encoder; the log-mel front end and the output head stay fp32
        nodes = [n.name for n in g.node if n.op_type in ("MatMul", "Gemm") and len(n.input) > 1
                 and n.input[1] in inits and "/frontend/" not in n.name and "/ctc/" not in n.name]
        quantize_dynamic(fp32, q8, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"],
                         nodes_to_quantize=nodes, per_channel=True)
        files["int8"] = q8
    meta = {"sample_rate": SR, "chunk_samples": cfg.chunk_samples, "audio_cache": WIN - HOP,
            "frame_ms": cfg.stack * HOP * 1000 // SR, "frames_per_chunk": cfg.chunk_frames,
            "n_layers": cfg.n_layers, "left_frames": cfg.left_frames, "d_model": cfg.d_model,
            "conv_cache": cfg.conv_kernel - 1, "vocab": VOCAB, "blank": 0, "level": ck.get("level", "tajweed"),
            "tajweed_heads": ["ghunna", "qalqala", "tafkhim"], "dev_per": ck.get("dev_per"),
            "files": {k: os.path.basename(v) for k, v in files.items()},
            "sizes_mb": {k: round(os.path.getsize(v) / 1e6, 2) for k, v in files.items()}}
    if check:
        meta["max_abs_diff"] = {k: check_against_torch(model, v) for k, v in files.items()}
    with open(os.path.join(out, "almaher_stream.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def run_onnx_stream(sess, audio: np.ndarray, meta_like) -> np.ndarray:
    cs = meta_like["chunk_samples"]
    feeds = {"audio_cache": np.zeros((1, meta_like["audio_cache"]), np.float32),
             "att_cache": np.zeros((meta_like["n_layers"], 1, meta_like["left_frames"], meta_like["d_model"]), np.float32),
             "conv_cache": np.zeros((meta_like["n_layers"], 1, meta_like["d_model"], meta_like["conv_cache"]), np.float32),
             "offset": np.zeros((1,), np.int64)}
    n = int(np.ceil(len(audio) / cs))
    audio = np.pad(audio, (0, n * cs - len(audio))).astype(np.float32)
    outs = []
    for i in range(n):
        feeds["chunk"] = audio[None, i * cs:(i + 1) * cs]
        lp, tj, ac, at, cv, off = sess.run(None, feeds)
        feeds.update(audio_cache=ac, att_cache=at, conv_cache=cv, offset=off)
        outs.append(lp[0])
    return np.concatenate(outs)


def check_against_torch(model, onnx_path: str, seconds: float = 4.0) -> float:
    import onnxruntime as ort
    cfg = model.cfg
    rng = np.random.default_rng(0)
    audio = (rng.standard_normal(int(SR * seconds)) * 0.1).astype(np.float32)
    n = int(np.ceil(len(audio) / cfg.chunk_samples)) * cfg.chunk_samples
    audio = np.pad(audio, (0, n - len(audio)))
    with torch.no_grad():
        ref = model(torch.from_numpy(audio)[None])[0][0].numpy()
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    meta_like = {"chunk_samples": cfg.chunk_samples, "audio_cache": WIN - HOP, "n_layers": cfg.n_layers,
                 "left_frames": cfg.left_frames, "d_model": cfg.d_model, "conv_cache": cfg.conv_kernel - 1}
    got = run_onnx_stream(sess, audio, meta_like)
    # compare probabilities (log-probs of near-zero classes are noisy)
    return float(np.abs(np.exp(ref) - np.exp(got)).max())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-quant", action="store_true")
    a = ap.parse_args(argv)
    print(json.dumps(export(a.ckpt, a.out, quantize=not a.no_quant), indent=1))


if __name__ == "__main__":
    main()
