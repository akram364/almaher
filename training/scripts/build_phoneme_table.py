"""Write phonemes.json for the app: expected phonemes of every ayah, word by word.

  python scripts/build_phoneme_table.py --out export/phonemes.json [--tags]
Format: {"vocab": [...], "ayat": {"S:A": {"w0": first global word index, "p": "b i s m i|l l aa h i|..."}}}
With --tags each ayah also gets "m": [[token_index, madd_type, min_counts, max_counts], ...] for madd checks.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from almaher_asr.g2p import VOCAB, phonemize          # noqa: E402
from almaher_asr.quran_text import Quran               # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tags", action="store_true")
    a = ap.parse_args()
    q = Quran()
    table = {"vocab": VOCAB, "ayat": {}}
    for s, ay in q.all_ayat():
        ph = phonemize(q.words(s, ay))
        words = []
        for p in ph:
            while len(words) <= p.word:
                words.append([])
            words[p.word].append(p.tok)
        row = {"w0": q.word_offset(s, ay), "p": "|".join(" ".join(w) for w in words)}
        if a.tags:
            row["m"] = [[k, p.tags["madd"], *p.tags["counts"]] for k, p in enumerate(ph) if "madd" in p.tags]
        table["ayat"][f"{s}:{ay}"] = row
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(table, f, ensure_ascii=False, separators=(",", ":"))
    print(a.out, round(os.path.getsize(a.out) / 1e6, 2), "MB")
