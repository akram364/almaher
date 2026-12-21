"""Load the Quran text used by the Almaher app (h.json) and give per-ayah words."""
from __future__ import annotations

import json
import os
import urllib.request
from functools import lru_cache
from typing import List, Optional

H_JSON_URL = "https://raw.githubusercontent.com/akram364/almaher/main-4dudjs/h.json"
DEFAULT_PATHS = [os.environ.get("ALMAHER_H_JSON", ""), "h.json", "data/h.json",
                 "/mnt/project-files/almaher/h.json", "/content/h.json"]


def find_h_json(path: Optional[str] = None, download_to: str = "data/h.json") -> str:
    for p in ([path] if path else []) + DEFAULT_PATHS:
        if p and os.path.exists(p):
            return p
    os.makedirs(os.path.dirname(download_to) or ".", exist_ok=True)
    urllib.request.urlretrieve(H_JSON_URL, download_to)
    return download_to


class Quran:
    """Words in Uthmani script; ayah (s, a) is 1-based. Bismillah is only 1:1."""

    def __init__(self, path: Optional[str] = None):
        with open(find_h_json(path), encoding="utf-8") as f:
            d = json.load(f)
        self.w: List[str] = d["w"]
        self.ayah_start: List[int] = d["as"] + [len(self.w)]
        self.surah_first_ayah: List[int] = d["sa"]
        self.surah_ayah_count: List[int] = d["sc"]
        self.surah_name: List[str] = d["sn"]

    def gidx(self, s: int, a: int) -> int:
        if not (1 <= s <= 114 and 1 <= a <= self.surah_ayah_count[s - 1]):
            raise ValueError(f"no ayah {s}:{a}")
        return self.surah_first_ayah[s - 1] + a - 1

    def words(self, s: int, a: int) -> List[str]:
        g = self.gidx(s, a)
        return self.w[self.ayah_start[g]:self.ayah_start[g + 1]]

    def word_offset(self, s: int, a: int) -> int:
        """Index of the ayah's first word in the app's global word list."""
        return self.ayah_start[self.gidx(s, a)]

    def all_ayat(self):
        for s in range(1, 115):
            for a in range(1, self.surah_ayah_count[s - 1] + 1):
                yield s, a


@lru_cache(maxsize=1)
def default_quran() -> Quran:
    return Quran()
