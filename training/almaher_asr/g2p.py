"""Quran (Hafs 'an 'Asim) Uthmani text -> phoneme sequence with tajweed tags.

Input is the KFGQPC / Madinah Uthmani script as used by the Almaher app (h.json):
  ۡ  (U+06E1)  clear sukun  -> letter pronounced sakin (izhar)
  ْ  (U+0652)  round zero    -> letter never pronounced (e.g. alif after waw al-jama'a)
  ۠  (U+06E0)  oval zero     -> silent in wasl, pronounced in waqf (أَنَا۠)
  ً ٌ ٍ        stacked tanween -> izhar
  ࣰ ࣱ ࣲ        open tanween    -> ikhfa / idgham (decided by the next letter)
  ۢ ۭ          small meem      -> iqlab
  ٓ            maddah          -> madd far'i (muttasil / munfasil / lazim)
  ٰ ۥ ۦ ۧ      small alif/waw/yeh -> long vowels (silah)
  bare letter  -> not pronounced as written (assimilated / ikhfa / silent)

Output: list[Phone]; each Phone has a token from VOCAB and tags used by the
tajweed checker (madd type + expected counts, ghunna, qalqala, tafkhim ...).
Recitation unit = one ayah (or any word span) read from its start, stopping
(waqf) at its end.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

# ---------------------------------------------------------------- vocabulary
CONSONANTS = ["'", "b", "t", "th", "j", "H", "kh", "d", "dh", "r", "R", "z", "s",
              "sh", "S", "D", "T", "Z", "E", "gh", "f", "q", "k", "l", "L", "m",
              "n", "N", "h", "w", "y"]
VOWELS = ["a", "i", "u", "aa", "ii", "uu", "ee"]
BLANK = "<b>"
VOCAB = [BLANK] + CONSONANTS + VOWELS          # 39 symbols, index 0 = CTC blank
TOK2ID = {t: i for i, t in enumerate(VOCAB)}
# "base" level folds the tajweed allophones into their letters
BASE_FOLD = {"R": "r", "L": "l", "N": "n"}
LONG = {"aa", "ii", "uu", "ee"}
SHORT = {"a", "i", "u", "e"}
LONG_OF = {"a": "aa", "i": "ii", "u": "uu", "e": "ee"}
SHORT_OF = {v: k for k, v in LONG_OF.items()}

# madd type -> allowed counts (harakat) in Hafs via ash-Shatibiyya
MADD_COUNTS = {
    "tabii": (2, 2), "badal": (2, 2), "iwad": (2, 2), "silah_sughra": (2, 2),
    "harfi_tabii": (2, 2), "muttasil": (4, 5), "munfasil": (4, 5),
    "silah_kubra": (4, 5), "lazim_kalimi": (6, 6), "lazim_harfi": (6, 6),
    "arid": (2, 6), "leen": (2, 6), "leen_lazim": (4, 6),
}

# ---------------------------------------------------------------- characters
FATHA, DAMMA, KASRA = "\u064e", "\u064f", "\u0650"
TAN_F, TAN_D, TAN_K = "\u064b", "\u064c", "\u064d"          # stacked = izhar
OTAN_F, OTAN_D, OTAN_K = "\u08f0", "\u08f1", "\u08f2"       # open = ikhfa/idgham
SHADDA, SUKUN, ROUND0 = "\u0651", "\u06e1", "\u0652"
OVAL0 = "\u06e0"
MADDAH, HAMZA_A, HAMZA_B = "\u0653", "\u0654", "\u0655"
DAGGER = "\u0670"
SMALL_WAW, SMALL_YEH, SMALL_HYEH, SMALL_NOON = "\u06e5", "\u06e6", "\u06e7", "\u06e8"
MEEM_HI, MEEM_LO = "\u06e2", "\u06ed"
SEEN_HI, SEEN_LO = "\u06dc", "\u06e3"
IMALA, TASHEEL = "\u065c", "\u06ec"
TATWEEL, WASLA = "\u0640", "\u0671"

VOWEL_OF = {FATHA: "a", DAMMA: "u", KASRA: "i", TAN_F: "a", TAN_D: "u", TAN_K: "i",
            OTAN_F: "a", OTAN_D: "u", OTAN_K: "i"}
TANWEEN_IZHAR = {TAN_F, TAN_D, TAN_K}
TANWEEN_OPEN = {OTAN_F, OTAN_D, OTAN_K}

CONS_OF = {
    "\u0621": "'", "\u0623": "'", "\u0625": "'", "\u0624": "'", "\u0626": "'",
    "\u0628": "b", "\u062a": "t", "\u0629": "t", "\u062b": "th", "\u062c": "j",
    "\u062d": "H", "\u062e": "kh", "\u062f": "d", "\u0630": "dh", "\u0631": "r",
    "\u0632": "z", "\u0633": "s", "\u0634": "sh", "\u0635": "S", "\u0636": "D",
    "\u0637": "T", "\u0638": "Z", "\u0639": "E", "\u063a": "gh", "\u0641": "f",
    "\u0642": "q", "\u0643": "k", "\u0644": "l", "\u0645": "m", "\u0646": "n",
    "\u0647": "h", "\u0648": "w", "\u064a": "y", "\u0649": "y", "\u0627": "'",
}
HAMZAS = {"\u0621", "\u0623", "\u0625", "\u0624", "\u0626"}
MADD_LETTERS = {"\u0627", "\u0649", "\u0648", "\u064a", SMALL_WAW, SMALL_YEH}
BASE_CHARS = set(CONS_OF) | {WASLA, TATWEEL, SMALL_WAW, SMALL_YEH}
QALQALA = {"q", "T", "b", "j", "d"}
ISTILA = {"kh", "S", "D", "gh", "T", "q", "Z"}          # always heavy
IDGHAM_GHUNNA = {"n", "m", "w", "y"}
IKHFA = {"t", "th", "j", "d", "dh", "z", "s", "sh", "S", "D", "T", "Z", "f", "q", "k"}
ALWAYS_KASRA_WASL = {"ٱسۡم", "ٱبۡن", "ٱمۡرَأَ", "ٱمۡرُؤ", "ٱمۡرِي", "ٱثۡنَ", "ٱبۡنَت"}


@dataclass
class Cluster:
    base: str
    marks: List[str] = field(default_factory=list)
    word: int = 0
    first_in_word: bool = False
    last_in_word: bool = False

    def has(self, *m):
        return any(x in self.marks for x in m)

    @property
    def vowel(self) -> Optional[str]:
        if IMALA in self.marks:
            return "e"
        for m in self.marks:
            if m in VOWEL_OF:
                return VOWEL_OF[m]
        return None

    @property
    def tanween(self) -> Optional[str]:
        for m in self.marks:
            if m in TANWEEN_IZHAR:
                return "izhar"
            if m in TANWEEN_OPEN:
                return "open"
        return None

    @property
    def bare(self) -> bool:
        return not (self.vowel or self.has(SHADDA, SUKUN, MEEM_HI, MEEM_LO))


@dataclass
class Phone:
    tok: str
    word: int
    tags: Dict[str, object] = field(default_factory=dict)

    def __repr__(self):
        t = ",".join(f"{k}={v}" for k, v in self.tags.items())
        return f"{self.tok}" + (f"[{t}]" if t else "")


# ------------------------------------------------------- muqatta'at (by hand)
def _P(seq: str, word: int = 0) -> List[Phone]:
    out = []
    for item in seq.split():
        tok, _, tag = item.partition("/")
        tags: Dict[str, object] = {}
        if tag == "6":
            tags = {"madd": "lazim_harfi"}
        elif tag == "2":
            tags = {"madd": "harfi_tabii"}
        elif tag == "L":
            tags = {"madd": "leen_lazim"}
        elif tag == "g":
            tags = {"ghunna": "idgham"}
        elif tag == "x":
            tags = {"ghunna": "ikhfa"}
        elif tag == "Q":
            tags = {"qalqala": "kubra"}
        if "madd" in tags:
            tags["counts"] = MADD_COUNTS[tags["madd"]]
        out.append(Phone(tok, word, tags))
    return out


MUQATTAAT = {
    "الٓمٓ": "' a l i f l aa/6 m/g m ii/6 m",
    "الٓمٓصٓ": "' a l i f l aa/6 m/g m ii/6 m S aa/6 d/Q",
    "الٓر": "' a l i f l aa/6 m R aa/2",
    "الٓمٓر": "' a l i f l aa/6 m/g m ii/6 m R aa/2",
    "كٓهيعٓصٓ": "k aa/6 f h aa/2 y aa/2 E a y/L N/x S aa/6 d/Q",
    "طه": "T aa/2 h aa/2",
    "طسٓمٓ": "T aa/2 s ii/6 m/g m ii/6 m",
    "طسٓ": "T aa/2 s ii/6 n",
    "يسٓ": "y aa/2 s ii/6 n",
    "صٓ": "S aa/6 d/Q",
    "حمٓ": "H aa/2 m ii/6 m",
    "عٓسٓقٓ": "E a y/L n s ii/6 N/x q aa/6 f",
    "قٓ": "q aa/6 f",
    "نٓ": "n uu/6 n",
}


# ---------------------------------------------------------------- parsing
def parse_word(word: str, widx: int) -> List[Cluster]:
    raw: List[Cluster] = []
    for ch in word:
        if ch in BASE_CHARS:
            raw.append(Cluster(ch, [], widx))
        elif raw:
            raw[-1].marks.append(ch)
    out: List[Cluster] = []
    for c in raw:
        if c.base == TATWEEL:
            if HAMZA_A in c.marks or HAMZA_B in c.marks:
                c.base = "\u0621"
            elif SMALL_HYEH in c.marks:
                c.base = "\u064a"
            elif SMALL_NOON in c.marks:
                c.base = "\u0646"
            elif DAGGER not in c.marks:
                continue                              # pure elongation stroke
        elif c.base in ("\u064a", "\u0648", "\u0627", "\u0649") and (HAMZA_A in c.marks or HAMZA_B in c.marks):
            c.base = "\u0621"                         # letter is only a hamza seat
        elif c.base == "\u0627" and TASHEEL in c.marks:
            c.base = "\u0621"
            c.marks.append(FATHA)
        if c.base == "\u0635" and SEEN_HI in c.marks:
            c.base = "\u0633"                         # يبصط / بصطة read with seen
        marks = [m for m in c.marks if m not in (HAMZA_A, HAMZA_B, SMALL_HYEH, SMALL_NOON, SEEN_HI, SEEN_LO, TASHEEL)]
        if DAGGER in marks:                           # split dagger alif into its own long-a unit
            k = marks.index(DAGGER)
            before, after = marks[:k], marks[k + 1:]
            if c.base != TATWEEL:
                out.append(Cluster(c.base, before, widx))
            out.append(Cluster(DAGGER, after, widx))
        else:
            c.marks = marks
            out.append(c)
    if out:
        out[0].first_in_word = True
        out[-1].last_in_word = True
    return out


def _skeleton(word: str) -> str:
    return "".join(ch for ch in word if ch in CONS_OF or ch == WASLA).replace(WASLA, "\u0627")


# ---------------------------------------------------------------- main G2P
def phonemize(words: Sequence[str], start: bool = True, waqf: bool = True) -> List[Phone]:
    """Phonemize a span of Uthmani words read from its start and stopped at its end."""
    out: List[Phone] = []
    units: List[Cluster] = []
    muq: Dict[int, str] = {}
    for wi, w in enumerate(words):
        if wi == 0 and start and w in MUQATTAAT:
            muq[wi] = w
            continue
        units.extend(parse_word(w, wi))

    def emit(tok, wi, **tags):
        out.append(Phone(tok, wi, dict(tags)))
        return out[-1]

    if 0 in muq:
        out.extend(_P(MUQATTAAT[muq[0]], 0))
    pending: Dict[str, object] = {}       # rule carried from a dropped letter to the next consonant
    n = len(units)
    for i, c in enumerate(units):
        nxt = units[i + 1] if i + 1 < n else None
        b, wi = c.base, c.word
        utt_start = (len(out) == 0)

        # ---- hamzat al-wasl
        if b == WASLA:
            if utt_start:
                nb = nxt.base if nxt else ""
                if nb == "\u0644":
                    v = "a"
                else:
                    w = words[wi]
                    if any(w.startswith(p) for p in ALWAYS_KASRA_WASL):
                        v = "i"
                    else:
                        third = units[i + 2] if i + 2 < n and units[i + 2].word == wi else None
                        v = "u" if third is not None and third.vowel == "u" else "i"
                emit("'", wi, wasl=True)
                emit(v, wi, wasl=True)
            else:
                # two sakins meet: a word-final long vowel before the wasl is shortened
                if out and out[-1].tok in LONG and out[-1].word != wi:
                    out[-1].tok = SHORT_OF[out[-1].tok]
                    out[-1].tags = {"shortened": True}
            continue

        # ---- dagger alif / long a carried by a silent seat
        if b == DAGGER:
            prev = out[-1] if out else None
            if prev and prev.tok in SHORT and prev.word == wi:
                prev.tok = LONG_OF[prev.tok]
                ph = prev
            elif prev and prev.tok in LONG and prev.word == wi:
                ph = prev
            else:
                ph = emit("aa", wi)
            _tag_madd(ph, c, nxt, units, i, out)
            continue

        # ---- madd / seat letters without a vowel
        if b in MADD_LETTERS and c.bare and not c.has(SHADDA, SUKUN):
            if c.has(ROUND0):
                continue
            if nxt is not None and nxt.base == DAGGER and nxt.word == wi:
                continue                              # seat of a dagger alif (صلوٰة, على)
            if c.has(OVAL0):
                if waqf and i == n - 1 and out and out[-1].tok == "a":
                    out[-1].tok = "aa"
                    out[-1].tags = {"madd": "tabii", "counts": MADD_COUNTS["tabii"]}
                continue
            prev = out[-1] if out else None
            prev_unit = units[i - 1] if i > 0 else None
            want = {"\u0627": "a", "\u0649": "a", "\u0648": "u", SMALL_WAW: "u",
                    "\u064a": "i", SMALL_YEH: "i"}[b]
            if (prev and prev.tok in SHORT and prev_unit is not None and prev_unit.word == wi
                    and prev_unit.tanween is None and (prev.tok == want or (want == "a" and prev.tok == "e"))):
                prev.tok = LONG_OF[prev.tok]
                _tag_madd(prev, c, nxt, units, i, out)
            continue

        # ---- consonant
        tok = CONS_OF.get(b)
        if tok is None:
            continue
        if b == "\u0627":          # alif carrying a vowel at a word start = hamza
            tok = "'"
        if tok == "'" and c.has(MADDAH) and c.vowel is None and not c.has(SHADDA, SUKUN):
            emit("'", wi)                                   # ٱلۡأٓخِرَة : hamza + long a (badal)
            emit("aa", wi, madd="badal", counts=MADD_COUNTS["badal"])
            continue
        if c.bare:
            # letter written without any mark: assimilated or hidden
            if nxt is not None and nxt.has(SHADDA):
                ntok = CONS_OF.get(nxt.base, "")
                if tok == "n":
                    pending = {"idgham": "ghunna" if ntok in IDGHAM_GHUNNA else "bila_ghunna"}
                elif tok == "m":
                    pending = {"idgham": "shafawi"}
                elif tok == "l" and c.word == nxt.word and i > 0 and units[i - 1].base == WASLA:
                    pending = {"idgham": "shamsiyya"}
                else:
                    pending = {"idgham": "mithlayn" if ntok == tok else "mutajanisayn"}
                continue
            if tok == "n" and nxt is not None:
                ntok = CONS_OF.get(nxt.base, "")
                if ntok in ("w", "y"):
                    pending = {"idgham": "naqis", "ghunna": "idgham"}
                    continue
                emit("N", wi, ghunna="ikhfa", heavy_next=ntok in ISTILA)
                continue
            if tok == "m":
                nb = CONS_OF.get(nxt.base, "") if nxt else ""
                if nb == "b":
                    emit("m", wi, ghunna="ikhfa_shafawi")
                else:
                    emit("m", wi)
                continue
            if not (waqf and i == n - 1):
                emit(tok, wi, sakin=True, note="bare")
                continue
        tags: Dict[str, object] = {}
        if pending:
            tags.update(pending)
            pending = {}
        if tok in ISTILA:
            tags["heavy"] = True
        if c.has(SHADDA):
            g = dict(tags)
            if tok in ("n", "m"):
                g["ghunna"] = "mushaddad" if "idgham" not in g else "idgham"
            elif tags.get("idgham") == "ghunna":
                g["ghunna"] = "idgham"
            emit(tok, wi, **g)
            emit(tok, wi, **g)
        elif c.has(MEEM_HI, MEEM_LO) and tok == "n":
            emit("m", wi, ghunna="iqlab")
            continue
        else:
            emit(tok, wi, **tags)
        v = c.vowel
        if v is None:
            if c.has(SUKUN) or c.bare:
                out[-1].tags["sakin"] = True
                if tok in QALQALA:
                    out[-1].tags["qalqala"] = "sughra"
            continue
        if v == "a" and tok == "l" and c.has(SHADDA) and nxt is not None and nxt.base == "\u0647" \
                and not nxt.has(SUKUN) and "لله" in _skeleton(words[wi]):
            emit("aa", wi, madd="tabii", counts=MADD_COUNTS["tabii"])     # lafz al-jalala
        else:
            emit(v, wi)
        tw = c.tanween
        nw = next((u for u in units[i + 1:] if u.word != wi), None)        # first letter of the next word
        if tw is None and c.has(MEEM_HI, MEEM_LO):
            emit("m", wi, ghunna="iqlab", tanween=True)
        elif tw:
            if c.has(MEEM_HI, MEEM_LO):
                emit("m", wi, ghunna="iqlab", tanween=True)
            elif nw is not None and nw.base == WASLA:
                emit("n", wi, tanween=True)
                emit("i", wi, tanween=True)
            elif tw == "izhar" or nw is None:
                emit("n", wi, tanween=True)
            else:
                ntok = CONS_OF.get(nw.base, "")
                if nw.has(SHADDA):
                    pending = {"idgham": "ghunna" if ntok in IDGHAM_GHUNNA else "bila_ghunna"}
                elif ntok in ("w", "y"):
                    pending = {"idgham": "naqis", "ghunna": "idgham"}
                elif ntok in IKHFA:
                    emit("N", wi, ghunna="ikhfa", tanween=True)
                else:
                    emit("n", wi, tanween=True)

    _lafz_jalala(out, words)
    if waqf:
        _apply_waqf(out, units, words)
    _ra(out, words)
    _leen(out, waqf)
    return out


def _tag_madd(ph: Phone, c: Cluster, nxt: Optional[Cluster], units, i, out):
    kind = "tabii"
    if c.base in (SMALL_WAW, SMALL_YEH):
        kind = "silah_kubra" if c.has(MADDAH) else "silah_sughra"
    elif c.has(MADDAH):
        same = [u for u in units[i + 1:] if u.word == c.word and not u.has(ROUND0, OVAL0)]
        nx = same[0] if same else None
        if nx is not None and nx.base in HAMZAS:
            kind = "muttasil"
        elif nx is not None and (nx.has(SHADDA, SUKUN) or nx.bare):
            kind = "lazim_kalimi"
        elif nx is None:
            kind = "munfasil"
        else:
            kind = "muttasil"
    else:
        k = out.index(ph) if ph in out else -1
        if k >= 1 and out[k - 1].tok == "'" and not out[k - 1].tags.get("wasl"):
            kind = "badal"
    ph.tags = {"madd": kind, "counts": MADD_COUNTS[kind]}


def _lafz_jalala(out: List[Phone], words):
    for k in range(1, len(out) - 2):
        if out[k].tok == "l" and out[k + 1].tok == "l" and out[k + 2].tok == "aa" and k + 3 < len(out) and out[k + 3].tok == "h":
            sk = _skeleton(words[out[k].word])
            if "لله" not in sk:
                continue
            prev = next((p for p in reversed(out[:k]) if p.tok in SHORT | LONG), None)
            if prev is None or prev.tok in ("a", "u", "aa", "uu"):
                out[k].tok = out[k + 1].tok = "L"
                out[k].tags["heavy"] = out[k + 1].tags["heavy"] = True


def _apply_waqf(out: List[Phone], units: List[Cluster], words):
    if not out:
        return
    last_w = out[-1].word
    # tanween at the stop
    if out[-1].tags.get("tanween"):
        while out and out[-1].tags.get("tanween"):
            out.pop()
        lastu = next((u for u in reversed(units) if u.word == last_w and u.base not in MADD_LETTERS | {DAGGER}), None)
        is_ta = lastu is not None and lastu.base == "\u0629"
        if out and out[-1].tok == "a" and not is_ta:
            out[-1].tok = "aa"
            out[-1].tags = {"madd": "iwad", "counts": MADD_COUNTS["iwad"]}
        elif out and out[-1].tok in SHORT:
            out.pop()
    else:
        # silah of the pronoun is dropped at the stop
        if out[-1].tok in LONG and str(out[-1].tags.get("madd", "")).startswith("silah"):
            out[-1].tok = SHORT_OF[out[-1].tok]
            out[-1].tags = {}
        if out[-1].tok in SHORT:
            out.pop()
    lastu = next((u for u in reversed(units) if u.word == last_w and u.base not in MADD_LETTERS | {DAGGER}), None)
    if out and out[-1].tok == "t" and lastu is not None and lastu.base == "\u0629":
        out[-1].tok = "h"
    if out and out[-1].tok not in SHORT | LONG:
        fin = out[-1]
        fin.tags["sakin"] = True
        fin.tags["waqf"] = True
        if fin.tok in QALQALA:
            fin.tags["qalqala"] = "kubra"
        j = len(out) - 2
        if j >= 0 and out[j].tok == fin.tok:          # final shadda stays doubled
            j -= 1
        if j >= 0 and out[j].tok in LONG and out[j].tags.get("madd") in (None, "tabii", "badal", "silah_sughra"):
            out[j].tags = {"madd": "arid", "counts": MADD_COUNTS["arid"]}


def _ra(out: List[Phone], words):
    vow = SHORT | LONG
    for k, p in enumerate(out):
        if p.tok != "r":
            continue
        nxtv = out[k + 1].tok if k + 1 < len(out) else None
        if nxtv == "r" and k + 2 < len(out):
            nxtv = out[k + 2].tok
        if nxtv in vow:
            heavy = nxtv in ("a", "u", "aa", "uu")
        else:                                          # ra sakin
            j = k - 1
            if j >= 0 and out[j].tok == "y":
                heavy = False
            else:
                if j >= 0 and out[j].tok not in vow and out[j].tags.get("sakin") and p.tags.get("waqf"):
                    j -= 1                               # waqf: look past one sakin letter
                pv = out[j] if j >= 0 else None
                if pv is None or pv.tok not in vow:
                    heavy = True
                elif pv.tok in ("i", "ii", "ee"):
                    aridah = pv.word != p.word or pv.tags.get("wasl")
                    after = out[k + 1] if k + 1 < len(out) else None
                    istila = after is not None and after.word == p.word and after.tok in ISTILA and \
                        not (k + 2 < len(out) and out[k + 2].tok in ("i", "ii"))
                    heavy = bool(aridah or istila)
                else:
                    heavy = True
        if heavy:
            p.tok = "R"
            p.tags["heavy"] = True


def _leen(out: List[Phone], waqf: bool):
    if not waqf or len(out) < 3:
        return
    fin = len(out) - 1
    if out[fin].tok in SHORT | LONG:
        return
    j = fin - 1
    if out[j].tok == out[fin].tok:
        j -= 1
    if j >= 1 and out[j].tok in ("w", "y") and out[j].tags.get("sakin") and out[j - 1].tok == "a":
        out[j].tags.update({"madd": "leen", "counts": MADD_COUNTS["leen"]})


# ---------------------------------------------------------------- helpers
def tokens(phones: Sequence[Phone], level: str = "tajweed") -> List[str]:
    if level == "base":
        return [BASE_FOLD.get(p.tok, p.tok) for p in phones]
    return [p.tok for p in phones]


def ids(phones: Sequence[Phone], level: str = "tajweed") -> List[int]:
    return [TOK2ID[t] for t in tokens(phones, level)]


def to_string(phones: Sequence[Phone], level: str = "tajweed") -> str:
    return " ".join(tokens(phones, level))
