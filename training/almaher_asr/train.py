"""Train the streaming phoneme CTC model.

  python -m almaher_asr.train --train data/train.jsonl --dev data/dev.jsonl --out runs/v1 --preset small

Stage 2 (optional tajweed heads): after a first model exists, run
  python -m almaher_asr.align --model runs/v1/best.pt --manifest data/train.jsonl --labels data/tajweed_train.jsonl
and continue training with  --tajweed-labels data/tajweed_train.jsonl --resume runs/v1/best.pt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from .augment import Augmenter
from .g2p import TOK2ID, VOCAB, BASE_FOLD
from .model import ModelConfig, RecitationModel, count_params, SR, HOP

PRESETS = {
    "tiny": dict(d_model=64, n_layers=3, n_heads=2, left_frames=16),        # code checks only
    "small": dict(d_model=176, n_layers=14, n_heads=4),                     # ~10 M params, phone default
    "medium": dict(d_model=256, n_layers=16, n_heads=4),                    # ~23 M params, stronger phones
}


def load_manifest(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def token_ids(tokens: str, level: str) -> List[int]:
    toks = tokens.split()
    if level == "base":
        toks = [BASE_FOLD.get(t, t) for t in toks]
    return [TOK2ID[t] for t in toks]


def read_audio(path: str) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x[:, 0]
    if sr != SR:
        x = np.interp(np.linspace(0, len(x) - 1, int(len(x) * SR / sr)), np.arange(len(x)), x).astype(np.float32)
    return x


class RecitationSet(Dataset):
    def __init__(self, recs, level="tajweed", augment: Optional[Augmenter] = None, tajweed: Optional[Dict] = None):
        self.recs, self.level, self.aug, self.tajweed = recs, level, augment, tajweed or {}

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        x = read_audio(r["audio"])
        lab = self.tajweed.get(r["audio"])
        if self.aug is not None:
            if lab is None:
                from .augment import speed
                f = self.aug.speed_factor()
                if f != 1.0:
                    x = speed(x, f)
            x = self.aug(x)
        return torch.from_numpy(x), torch.tensor(token_ids(r["tokens"], self.level)), \
            (torch.tensor(lab, dtype=torch.float32) if lab is not None else None)


class DurationBatches(Sampler):
    """Batches of similar length holding at most max_sec seconds of audio."""

    def __init__(self, recs, max_sec: float, shuffle=True, seed=0):
        self.recs, self.max_sec, self.shuffle, self.seed, self.epoch = recs, max_sec, shuffle, seed, 0

    def _batches(self):
        idx = sorted(range(len(self.recs)), key=lambda i: self.recs[i]["dur"])
        out, cur, longest = [], [], 0.0
        for i in idx:
            d = self.recs[i]["dur"] * 1.12
            if cur and max(longest, d) * (len(cur) + 1) > self.max_sec:
                out.append(cur)
                cur, longest = [], 0.0
            cur.append(i)
            longest = max(longest, d)
        if cur:
            out.append(cur)
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(out)
        return out

    def __iter__(self):
        b = self._batches()
        self.epoch += 1
        return iter(b)

    def __len__(self):
        return len(self._batches())


def collate(items):
    xs, ys, labs = zip(*items)
    n = torch.tensor([len(x) for x in xs])
    X = torch.zeros(len(xs), int(n.max()))
    for i, x in enumerate(xs):
        X[i, :len(x)] = x
    yl = torch.tensor([len(y) for y in ys])
    Y = torch.cat(ys)
    L = None
    if any(l is not None for l in labs):
        T = max(l.shape[0] for l in labs if l is not None)
        L = torch.full((len(xs), T, 3), -1.0)
        for i, l in enumerate(labs):
            if l is not None:
                L[i, :l.shape[0]] = l
    return X, n, Y, yl, L


# ------------------------------------------------------------------ metrics
def greedy(lp: torch.Tensor, length: int) -> List[int]:
    best = lp[:length].argmax(-1).tolist()
    out, prev = [], -1
    for b in best:
        if b != prev and b != 0:
            out.append(b)
        prev = b
    return out


def edit_distance(a, b) -> int:
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[-1]


@torch.no_grad()
def evaluate(model, loader, device, max_batches: int = 0):
    model.eval()
    errs = toks = 0
    per_rec: Dict[str, List[int]] = {}
    for k, (X, n, Y, yl, _) in enumerate(loader):
        lp, _, L = model(X.to(device), n.to(device))
        off = 0
        for i in range(X.shape[0]):
            ref = Y[off:off + yl[i]].tolist()
            off += yl[i]
            hyp = greedy(lp[i].float().cpu(), int(L[i]))
            e = edit_distance(ref, hyp)
            errs += e
            toks += len(ref)
        if max_batches and k + 1 >= max_batches:
            break
    model.train()
    return errs / max(1, toks)


# ------------------------------------------------------------------ training
def compute_cmvn(model, recs, n=400):
    feats = []
    for r in random.Random(1).sample(recs, min(n, len(recs))):
        x = torch.from_numpy(read_audio(r["audio"]))[None]
        with torch.no_grad():
            feats.append(model.frontend(model.pad_audio(x))[0])
    f = torch.cat(feats)
    model.frontend.mean.copy_(f.mean(0))
    model.frontend.istd.copy_(1.0 / (f.std(0) + 1e-5))


def save(path, model, step, per, args, opt=None, best=None):
    ck = {"model": model.state_dict(), "config": model.cfg.to_dict(), "vocab": VOCAB,
          "level": args.level, "step": step, "dev_per": per, "best_per": best}
    if opt is not None:
        ck["opt"] = opt.state_dict()
    tmp = path + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, path)          # never leave a half-written checkpoint on Drive


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = RecitationModel(ModelConfig(**ck["config"]))
    m.load_state_dict(ck["model"])
    return m.to(device), ck


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", default="small", choices=list(PRESETS))
    ap.add_argument("--level", default="tajweed", choices=["tajweed", "base"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--batch-sec", type=float, default=480.0, help="seconds of audio per batch")
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--warmup", type=int, default=2500)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--noise-dir", default=None)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--resume", default=None, help="checkpoint; with last.pt the optimizer and step continue too")
    ap.add_argument("--save-every", type=int, default=500, help="write last.pt every N steps (for Colab disconnects)")
    ap.add_argument("--tajweed-labels", default=None)
    ap.add_argument("--tajweed-weight", type=float, default=0.3)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-batches", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-limit-hours", type=float, default=0,
                    help="stop cleanly after this long (Kaggle sessions end at 12 h); run again with --resume last.pt")
    args = ap.parse_args(argv)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_recs, dev_recs = load_manifest(args.train), load_manifest(args.dev)

    ck = None
    if args.resume:
        model, ck = load_checkpoint(args.resume, device)
        print(f"resumed {args.resume} (step {ck.get('step')}, dev PER {ck.get('dev_per')})")
    else:
        model = RecitationModel(ModelConfig(vocab_size=len(VOCAB), **PRESETS[args.preset])).to(device)
        compute_cmvn(model, train_recs)
    print(f"params {count_params(model) / 1e6:.2f} M  device {device}  train {len(train_recs)} "
          f"({sum(r['dur'] for r in train_recs) / 3600:.1f} h)")
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({"model": model.cfg.to_dict(), "args": vars(args)}, f, indent=1)

    taj = None
    if args.tajweed_labels:
        taj = {}
        for r in load_manifest(args.tajweed_labels):
            taj[r["audio"]] = r["labels"]
    aug = None if args.no_augment else Augmenter(args.noise_dir)
    tr = DataLoader(RecitationSet(train_recs, args.level, aug, taj), batch_sampler=DurationBatches(train_recs, args.batch_sec),
                    collate_fn=collate, num_workers=args.workers, persistent_workers=args.workers > 0)
    dv = DataLoader(RecitationSet(dev_recs, args.level), batch_sampler=DurationBatches(dev_recs, args.batch_sec, False),
                    collate_fn=collate, num_workers=args.workers)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-3)
    total = args.max_steps or args.epochs * len(tr) // args.accum

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        return args.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - args.warmup) / max(1, total - args.warmup))))

    use_amp = args.amp and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best = float("inf")
    step, t0 = 0, time.time()
    if ck is not None and "opt" in ck and not args.tajweed_labels:
        opt.load_state_dict(ck["opt"])
        step = int(ck.get("step") or 0)
        best = float(ck.get("best_per") or ck.get("dev_per") or float("inf"))
        print(f"continuing from step {step}")
    model.train()
    done = False
    for epoch in range(10 ** 9 if args.max_steps else args.epochs):
        for k, (X, n, Y, yl, L) in enumerate(tr):
            X, n = X.to(device), n.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                lp, tj, fl = model(X, n)
            loss = F.ctc_loss(lp.float().transpose(0, 1), Y.to(device), fl, yl.to(device), blank=0,
                              reduction="mean", zero_infinity=True)
            if L is not None:
                L = L.to(device)
                T = min(L.shape[1], tj.shape[1])
                lab, lo = L[:, :T], tj[:, :T].float()
                m = lab >= 0
                if m.any():
                    loss = loss + args.tajweed_weight * F.binary_cross_entropy_with_logits(lo[m], lab[m])
            scaler.scale(loss / args.accum).backward()
            if (k + 1) % args.accum:
                continue
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0:
                print(f"ep {epoch} step {step}/{total} loss {loss.item():.3f} lr {lr_at(step):.2e} "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
            if step % args.eval_every == 0 or step == total:
                per = evaluate(model, dv, device, args.eval_batches)
                print(f"== step {step} dev PER {per * 100:.2f}%", flush=True)
                if per < best:
                    best = per
                    save(os.path.join(args.out, "best.pt"), model, step, per, args, best=best)
                save(os.path.join(args.out, "last.pt"), model, step, per, args, opt, best)
            elif step % args.save_every == 0:
                save(os.path.join(args.out, "last.pt"), model, step, None, args, opt, best)
            if step >= total:
                done = True
                break
            if args.time_limit_hours and time.time() - t0 > args.time_limit_hours * 3600:
                per = evaluate(model, dv, device, args.eval_batches)
                print(f"== time limit reached at step {step}/{total}, dev PER {per * 100:.2f}% "
                      f"(run again with --resume {args.out}/last.pt to continue)", flush=True)
                if per < best:
                    best = per
                    save(os.path.join(args.out, "best.pt"), model, step, per, args, best=best)
                save(os.path.join(args.out, "last.pt"), model, step, per, args, opt, best)
                done = True
                break
        if done:
            break
    if not os.path.exists(os.path.join(args.out, "best.pt")):
        per = evaluate(model, dv, device, args.eval_batches)
        best = per
        save(os.path.join(args.out, "best.pt"), model, step, per, args, best=best)
    with open(os.path.join(args.out, "progress.json"), "w") as f:
        json.dump({"step": step, "total": total, "finished": step >= total, "best_dev_per": best}, f)
    print(f"done. step {step}/{total}, best dev PER {best * 100:.2f}%  ({args.out}/best.pt)")


if __name__ == "__main__":
    main()
