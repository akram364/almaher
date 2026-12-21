"""Tracker and tajweed checks on synthetic CTC outputs (no trained model needed)."""
import numpy as np

from almaher_asr.align import check, forced_align
from almaher_asr.g2p import TOK2ID, VOCAB, phonemize, SHORT, LONG
from almaher_asr.quran_text import Quran
from almaher_asr.tracker import StreamTracker

Q = Quran()
V = len(VOCAB)


def fake_logp(phones, haraka=0.12, frame=0.04, madd_override=None, rng=None):
    """Spike in the middle of each sound, blanks elsewhere, like a trained CTC model."""
    rng = rng or np.random.default_rng(0)
    t, centers, k = 0.2, [], 0
    while k < len(phones):
        p = phones[k]
        n = 1
        while k + n < len(phones) and phones[k + n].tok == p.tok and p.tok not in SHORT | LONG:
            n += 1
        if p.tok in SHORT:
            d = haraka
        elif p.tok in LONG:
            c = p.tags.get("counts", (2, 2))
            cnt = (c[0] + c[1]) / 2
            if madd_override and p.tags.get("madd") in madd_override:
                cnt = madd_override[p.tags["madd"]]
            d = haraka * cnt
        else:
            d = 0.07 * n
        if n == 1:
            centers.append((t + d / 2, p.tok))
        else:                                  # geminate: two spikes inside one long sound
            centers += [(t + d * 0.3, p.tok), (t + d * 0.7, p.tok)]
        t += d
        k += n
    T = int((t + 0.2) / frame) + 1
    lp = np.full((T, V), -8.0)
    lp[:, 0] = -0.01
    for c, tok in centers:
        f = int(c / frame)
        lp[f, :] = -8.0
        lp[f, TOK2ID[tok]] = -0.01
    return lp + rng.normal(0, 0.05, lp.shape)


def run_tracker(phones, lp, chunk=4):
    tr = StreamTracker([TOK2ID[p.tok] for p in phones], [p.word for p in phones])
    ev = []
    for i in range(0, len(lp), chunk):
        ev += tr.push(lp[i:i + chunk])
    return ev + tr.finish()


def test_forced_align_order():
    ph = phonemize(Q.words(1, 2))
    lp = fake_logp(ph)
    spans, score = forced_align(lp, [TOK2ID[p.tok] for p in ph])
    assert [k for k, _, _ in spans] == list(range(len(ph)))
    assert all(spans[i][1] <= spans[i + 1][1] for i in range(len(spans) - 1))


def test_tracker_reveals_each_word_once_in_order():
    for s, a in [(1, 1), (1, 7), (2, 255), (112, 4)]:
        ph = phonemize(Q.words(s, a))
        ev = run_tracker(ph, fake_logp(ph))
        assert [e.word for e in ev] == list(range(len(Q.words(s, a)))), (s, a)
        assert all(e.ok for e in ev), (s, a, [(e.word, e.gop) for e in ev if not e.ok])


def test_tracker_reveals_quickly():
    ph = phonemize(Q.words(1, 7))
    lp = fake_logp(ph)
    ev = run_tracker(ph, lp, chunk=1)
    am = lp.argmax(-1)
    ids = [TOK2ID[p.tok] for p in ph]
    for e in ev[:-1]:
        last = max(i for i, p in enumerate(ph) if p.word == e.word)
        spike = max(t for t in range(e.frame + 1) if am[t] == ids[last])
        assert e.frame - spike <= 2            # within two 40 ms frames of the last phoneme


def test_tracker_detects_skipped_word():
    ph = phonemize(Q.words(112, 1))           # قُلۡ هُوَ ٱللَّهُ أَحَدٌ  — reciter forgets هُوَ
    said = [p for p in ph if p.word != 1]
    ev = run_tracker(ph, fake_logp(said))
    by = {e.word: e for e in ev}
    assert by[1].skipped and not by[1].ok
    assert by[0].ok and by[2].ok and by[3].ok


def test_tracker_flags_wrong_word():
    ph = phonemize(Q.words(112, 1))
    wrong = [p for p in ph if p.word != 3] + [p for p in phonemize(Q.words(113, 1)) if p.word == 3]
    ev = run_tracker(ph, fake_logp(wrong))
    assert all(e.word != 3 or not e.ok for e in ev)
    assert [e.word for e in ev if e.ok][:3] == [0, 1, 2]


def test_madd_too_short_is_flagged():
    w = Q.words(1, 7)
    ph = phonemize(w)
    good = check(fake_logp(ph), ph, len(w))
    assert not [f for f in good.findings if f.kind.startswith("madd")], good.findings
    assert abs(good.harakah_s - 0.12) < 0.04
    bad = check(fake_logp(ph, madd_override={"lazim_kalimi": 2}), ph, len(w))
    kinds = [(f.word, f.kind) for f in bad.findings]
    assert (8, "madd_short") in kinds                       # word 8 = ٱلضَّآلِّينَ


def test_madd_check_follows_reciter_pace():
    w = Q.words(2, 4)
    ph = phonemize(w)
    for h in (0.08, 0.2):                       # fast hadr vs slow tahqiq: both correct
        rep = check(fake_logp(ph, haraka=h), ph, len(w))
        assert not [f for f in rep.findings if f.kind.startswith("madd")], (h, rep.findings)
