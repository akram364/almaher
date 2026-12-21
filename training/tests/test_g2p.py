"""Unit tests for the Quran G2P. Needs the app's h.json (auto-downloaded if missing)."""
import pytest

from almaher_asr.g2p import phonemize, to_string, VOCAB, TOK2ID
from almaher_asr.quran_text import Quran

Q = Quran()


def ph(s, a):
    return phonemize(Q.words(s, a))


def tags_of(phones, key):
    return [(p.tok, p.tags[key]) for p in phones if key in p.tags]


@pytest.mark.parametrize("s,a,expected", [
    (1, 1, "b i s m i l l aa h i R R a H m aa n i R R a H ii m"),
    (1, 2, "' a l H a m d u l i l l aa h i R a b b i l E aa l a m ii n"),
    (1, 4, "m aa l i k i y a w m i d d ii n"),
    (1, 6, "' i h d i n a S S i R aa T a l m u s t a q ii m"),
    (1, 7, "S i R aa T a l l a dh ii n a ' a n E a m t a E a l a y h i m gh a y r i l m a gh D uu b i "
           "E a l a y h i m w a l a D D aa l l ii n"),
    (2, 1, "' a l i f l aa m m ii m"),
    (112, 1, "q u l h u w a L L aa h u ' a H a d"),
    (112, 2, "' a L L aa h u S S a m a d"),
    (112, 4, "w a l a m y a k u l l a h uu k u f u w a n ' a H a d"),
    (113, 2, "m i N sh a r r i m aa kh a l a q"),
    (108, 2, "f a S a l l i l i R a b b i k a w a n H a R"),
    (96, 1, "' i q R a ' b i s m i R a b b i k a l l a dh ii kh a l a q"),
    (56, 1, "' i dh aa w a q a E a t i l w aa q i E a h"),
    (99, 7, "f a m a y a E m a l m i th q aa l a dh a R R a t i n kh a y R a y a R a h"),
])
def test_ayah_strings(s, a, expected):
    assert to_string(ph(s, a)) == expected


def test_noon_rules():
    p = ph(2, 19)   # ... ظُلُمَٰتࣱ وَرَعۡدࣱ (idgham naqis) ... مُحِيطُۢ بِٱلۡكَٰفِرِينَ (iqlab)
    g = tags_of(p, "ghunna")
    assert ("w", "idgham") in g and ("m", "iqlab") in g
    p = ph(2, 5)    # هُدࣰى مِّن (idgham ghunna) مِّن رَّبِّهِمۡ (idgham bila ghunna)
    assert ("m", "ghunna") in tags_of(p, "idgham") and ("R", "bila_ghunna") in tags_of(p, "idgham")
    p = ph(2, 3)    # يُنفِقُونَ (ikhfa)
    assert ("N", "ikhfa") in tags_of(p, "ghunna")
    p = ph(2, 3)    # وَمِمَّا (meem mushaddada)
    assert ("m", "mushaddad") in tags_of(p, "ghunna")


def test_madd_types():
    kinds = {k for _, k in tags_of(ph(2, 4), "madd")}
    assert {"munfasil", "tabii", "arid", "badal"} <= kinds          # بِمَآ أُنزِلَ ، ٱلۡأٓخِرَة
    assert "muttasil" in {k for _, k in tags_of(ph(2, 5), "madd")}  # أُوْلَٰٓئِكَ
    assert "lazim_kalimi" in {k for _, k in tags_of(ph(1, 7), "madd")}  # ٱلضَّآلِّينَ
    assert "lazim_harfi" in {k for _, k in tags_of(ph(2, 1), "madd")}   # الٓمٓ
    assert "silah_kubra" in {k for _, k in tags_of(ph(10, 51), "madd")}  # بِهِۦٓ ءَآلۡـَٰٔنَ
    assert "iwad" in {k for _, k in tags_of(ph(4, 11), "madd")}       # حَكِيمࣰا (waqf)
    assert ("y", "leen") in tags_of(ph(106, 3), "madd")              # ٱلۡبَيۡتِ (waqf)
    counts = dict(tags_of(ph(1, 7), "counts"))
    assert counts["aa"] in [(6, 6), (2, 2)]


def test_qalqala_and_tafkhim():
    q = tags_of(ph(112, 3), "qalqala")   # يَلِدۡ (sughra) ... يُولَدۡ (kubra at the stop)
    assert ("d", "sughra") in q and q[-1] == ("d", "kubra")
    assert ("q", "kubra") in tags_of(ph(113, 1), "qalqala")
    s = to_string(ph(1, 1))
    assert "l l aa h" in s                            # بِسۡمِ ٱللَّهِ : light lam after kasra
    assert "L L aa h" in to_string(ph(112, 1))        # هُوَ ٱللَّهُ : heavy lam
    assert to_string(ph(11, 41)).split()[-1] == "m"
    assert "m a j r ee h aa" in to_string(ph(11, 41))  # the only imala in Hafs


def test_ra_rules():
    assert to_string(ph(108, 1)).endswith("k a w th a R")        # ٱلۡكَوۡثَرَ (waqf, after fatha)
    assert to_string(ph(2, 20)).endswith("q a d ii r")            # قَدِيرࣱ (waqf after yeh)
    assert "t u N dh i r h u m" in to_string(ph(2, 6))           # تُنذِرۡهُمۡ (light after kasra)


def test_vocab():
    assert VOCAB[0] == "<b>" and len(VOCAB) == len(set(VOCAB))
    for t in to_string(ph(2, 255)).split():
        assert t in TOK2ID


def test_whole_quran_runs():
    n = 0
    for s, a in Q.all_ayat():
        p = phonemize(Q.words(s, a))
        assert p, (s, a)
        assert all(x.tok in TOK2ID for x in p)
        n += 1
    assert n == 6236
