"""Download per-ayah recitations, convert to 16 kHz mono FLAC, write JSONL manifests.

Sources (riwayat Hafs only):
  everyayah  https://everyayah.com/data/<folder>/<SSS><AAA>.mp3   (one file per ayah)
  mp3quran   one file per surah + https://www.mp3quran.net/api/v3/ayat_timing  (cut per ayah)
  local      your own recordings: <dir>/<SSS><AAA>.(wav|mp3|m4a|ogg|flac)

Read the terms of every source before you use it (see README).  The script
only fetches what you list in reciters.yaml / on the command line.

Example (Colab):
  python -m almaher_asr.prepare_data --out /content/data \
      --everyayah Husary_64kbps Minshawy_Murattal_128kbps --surahs 1-114 \
      --test-reciters Minshawy_Murattal_128kbps
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from typing import Dict, Iterable, List, Optional, Tuple

from .g2p import phonemize, to_string
from .quran_text import Quran

UA = {"User-Agent": "almaher-training/1.0"}
EVERYAYAH = "https://everyayah.com/data/{folder}/{s:03d}{a:03d}.mp3"
MP3Q_TIMING = "https://www.mp3quran.net/api/v3/ayat_timing?surah={s}&read={read}"


def parse_range(spec: str, hi: int) -> List[int]:
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return [x for x in out if 1 <= x <= hi]


def _get(url: str, dest: str, tries: int = 4) -> bool:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return True
    tmp = dest + ".part"
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 16)
                    if not b:
                        break
                    f.write(b)
            os.replace(tmp, dest)
            return True
        except Exception as e:                       # noqa: BLE001
            if getattr(e, "code", None) == 404:
                return False
            time.sleep(1.5 * (k + 1))
    return False


def to_flac16k(src: str, dest: str, start: Optional[float] = None, end: Optional[float] = None) -> Optional[float]:
    """Convert any audio to 16 kHz mono FLAC (optionally a time slice). Returns duration in s."""
    if not (os.path.exists(dest) and os.path.getsize(dest) > 0):
        cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y"]
        if start is not None:
            cmd += ["-ss", f"{start:.3f}"]
        if end is not None:
            cmd += ["-to", f"{end:.3f}"]
        cmd += ["-i", src, "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", dest]
        if subprocess.run(cmd).returncode != 0:
            return None
    import soundfile as sf
    try:
        info = sf.info(dest)
        return info.frames / info.samplerate
    except Exception:                                # noqa: BLE001
        return None


def ayah_record(q: Quran, s: int, a: int, path: str, dur: float, reciter: str) -> Dict:
    words = q.words(s, a)
    phones = phonemize(words)
    return {"audio": path, "dur": round(dur, 3), "s": s, "a": a, "reciter": reciter,
            "word0": q.word_offset(s, a), "n_words": len(words),
            "tokens": to_string(phones), "word_of_token": [p.word for p in phones]}


# ------------------------------------------------------------------ sources
def fetch_everyayah(q: Quran, folder: str, ayat: List[Tuple[int, int]], out: str, workers: int) -> List[Dict]:
    raw = os.path.join(out, "raw", folder)
    wav = os.path.join(out, "audio", folder)
    os.makedirs(raw, exist_ok=True)
    os.makedirs(wav, exist_ok=True)
    probe = os.path.join(raw, "001001.mp3")
    if not _get(EVERYAYAH.format(folder=folder, s=1, a=1), probe):
        print(f"[everyayah] {folder}: not found, skipped (check the folder name)", file=sys.stderr)
        return []

    def job(sa):
        s, a = sa
        mp3 = os.path.join(raw, f"{s:03d}{a:03d}.mp3")
        if not _get(EVERYAYAH.format(folder=folder, s=s, a=a), mp3):
            return None
        fl = os.path.join(wav, f"{s:03d}{a:03d}.flac")
        d = to_flac16k(mp3, fl)
        return None if d is None else ayah_record(q, s, a, fl, d, folder)

    return _run(job, ayat, workers, f"everyayah/{folder}")


def fetch_mp3quran(q: Quran, read_id: int, server: str, name: str, surahs: List[int], out: str,
                   workers: int) -> List[Dict]:
    raw = os.path.join(out, "raw", name)
    wav = os.path.join(out, "audio", name)
    os.makedirs(raw, exist_ok=True)
    os.makedirs(wav, exist_ok=True)
    recs: List[Dict] = []
    for s in surahs:
        mp3 = os.path.join(raw, f"{s:03d}.mp3")
        tj = os.path.join(raw, f"{s:03d}.json")
        if not _get(server.rstrip("/") + f"/{s:03d}.mp3", mp3) or not _get(MP3Q_TIMING.format(s=s, read=read_id), tj):
            print(f"[mp3quran] {name} surah {s}: missing, skipped", file=sys.stderr)
            continue
        with open(tj, encoding="utf-8") as f:
            timing = {int(x["ayah"]): (x["start_time"] / 1000.0, x["end_time"] / 1000.0)
                      for x in json.load(f) if int(x.get("ayah", 0)) > 0}

        def job(a, s=s, mp3=mp3, timing=timing):
            st, en = timing[a]
            fl = os.path.join(wav, f"{s:03d}{a:03d}.flac")
            d = to_flac16k(mp3, fl, max(0.0, st - 0.05), en + 0.15)
            return None if d is None else ayah_record(q, s, a, fl, d, name)

        recs += _run(job, [a for a in sorted(timing) if a <= q.surah_ayah_count[s - 1]], workers,
                     f"mp3quran/{name}/{s}")
    return recs


def fetch_local(q: Quran, folder: str, name: str, out: str, workers: int) -> List[Dict]:
    wav = os.path.join(out, "audio", name)
    os.makedirs(wav, exist_ok=True)
    files = []
    for fn in sorted(os.listdir(folder)):
        stem, ext = os.path.splitext(fn)
        if ext.lower() in (".wav", ".mp3", ".m4a", ".ogg", ".flac", ".opus") and len(stem) == 6 and stem.isdigit():
            files.append((int(stem[:3]), int(stem[3:]), os.path.join(folder, fn)))

    def job(x):
        s, a, src = x
        fl = os.path.join(wav, f"{s:03d}{a:03d}.flac")
        d = to_flac16k(src, fl)
        return None if d is None else ayah_record(q, s, a, fl, d, name)

    return _run(job, files, workers, f"local/{name}")


def _run(job, items: Iterable, workers: int, label: str) -> List[Dict]:
    items = list(items)
    recs: List[Dict] = []
    t0 = time.time()
    with cf.ThreadPoolExecutor(workers) as ex:
        for k, r in enumerate(ex.map(job, items), 1):
            if r:
                recs.append(r)
            if k % 500 == 0 or k == len(items):
                print(f"[{label}] {k}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
    return recs


# ------------------------------------------------------------------ manifests
def write_manifests(recs: List[Dict], out: str, test_reciters: List[str], dev_frac: float,
                    max_dur: float, min_dur: float, seed: int = 0) -> Dict[str, int]:
    rng = random.Random(seed)
    keep = [r for r in recs if min_dur <= r["dur"] <= max_dur]
    split = {"train": [], "dev": [], "test": []}
    for r in keep:
        if r["reciter"] in test_reciters:
            split["test"].append(r)
        elif rng.random() < dev_frac:
            split["dev"].append(r)
        else:
            split["train"].append(r)
    os.makedirs(out, exist_ok=True)
    stats = {}
    for k, v in split.items():
        with open(os.path.join(out, f"{k}.jsonl"), "w", encoding="utf-8") as f:
            for r in v:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[k] = len(v)
        stats[k + "_hours"] = round(sum(r["dur"] for r in v) / 3600, 2)
    stats["skipped_by_duration"] = len(recs) - len(keep)
    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--h-json", default=None, help="the app's h.json (downloaded if missing)")
    ap.add_argument("--everyayah", nargs="*", default=[], help="everyayah.com folder names")
    ap.add_argument("--mp3quran", nargs="*", default=[], help="NAME:READ_ID:SERVER_URL")
    ap.add_argument("--local", nargs="*", default=[], help="NAME:DIR with files SSSAAA.ext")
    ap.add_argument("--surahs", default="1-114")
    ap.add_argument("--max-ayat", type=int, default=0, help="limit per reciter (0 = all), for quick tests")
    ap.add_argument("--test-reciters", nargs="*", default=[])
    ap.add_argument("--dev-frac", type=float, default=0.02)
    ap.add_argument("--max-dur", type=float, default=25.0)
    ap.add_argument("--min-dur", type=float, default=0.6)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    q = Quran(args.h_json)
    surahs = parse_range(args.surahs, 114)
    ayat = [(s, a) for s in surahs for a in range(1, q.surah_ayah_count[s - 1] + 1)]
    if args.max_ayat:
        ayat = ayat[:args.max_ayat]
    recs: List[Dict] = []
    for folder in args.everyayah:
        recs += fetch_everyayah(q, folder, ayat, args.out, args.workers)
    for spec in args.mp3quran:
        name, read_id, server = spec.split(":", 2)
        recs += fetch_mp3quran(q, int(read_id), server, name, surahs, args.out, args.workers)
    for spec in args.local:
        name, folder = spec.split(":", 1)
        recs += fetch_local(q, folder, name, args.out, args.workers)
    stats = write_manifests(recs, args.out, args.test_reciters, args.dev_frac, args.max_dur, args.min_dur)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
