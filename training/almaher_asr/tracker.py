"""Streaming word tracker: follows the reciter through the expected text, frame by frame.

This is the cheap, low-latency part that runs in the app after every 160 ms chunk.
Instead of free decoding it runs CTC Viterbi only over the phonemes that are
expected next (the ayah / page being recited), so it costs O(states) per 40 ms
frame and cannot "hallucinate" words that are not in the text.

* A word is revealed as soon as the best path has left its last phoneme.
* Each revealed word gets a confidence (GOP): forced score minus free best
  score over its frames.  Low confidence = wrong / unclear word.
* Skipping a word is allowed at a cost, and reported (the reciter forgot it).
* Extra speech (repeats, "umm") is absorbed by the blank states at a cost.
The JS / Kotlin stubs in app_stubs/ are line-by-line ports of this class.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

NEG = -1e9


@dataclass
class WordEvent:
    word: int
    frame: int
    gop: float
    ok: bool
    skipped: bool = False


class StreamTracker:
    def __init__(self, token_ids: Sequence[int], word_of_token: Sequence[int], blank: int = 0,
                 garbage: float = -3.5, skip_penalty: float = -8.0, ok_threshold: float = -2.5):
        self.ext = np.zeros(2 * len(token_ids) + 1, dtype=np.int64)
        self.ext[1::2] = token_ids
        self.blank = blank
        S = len(self.ext)
        self.word_of_state = np.full(S, -1)
        self.word_of_state[1::2] = word_of_token
        for s in range(0, S, 2):                    # a blank belongs to the word before it
            self.word_of_state[s] = self.word_of_state[s - 1] if s > 0 else -1
        self.n_words = int(max(word_of_token)) + 1 if len(word_of_token) else 0
        assert sorted(set(word_of_token)) == list(range(self.n_words)), "every word needs at least one phoneme"
        self.last_state = np.zeros(self.n_words, dtype=np.int64)
        self.first_blank = np.zeros(self.n_words, dtype=np.int64)
        for k, w in enumerate(word_of_token):
            self.last_state[w] = 2 * k + 1
        for k in range(len(word_of_token) - 1, -1, -1):
            self.first_blank[word_of_token[k]] = 2 * k
        # token -> next token without a blank in between.  Plain CTC forbids it for a repeated
        # token (geminate), but here the text is known, so a geminate the model emitted as one
        # spike still counts as both copies instead of stalling the tracker.
        self.skip_ok = np.zeros(S, dtype=bool)
        self.skip_ok[3::2] = True
        self.garbage, self.skip_penalty, self.ok_threshold = garbage, skip_penalty, ok_threshold
        self.delta = np.full(S, NEG)
        self.delta[0] = 0.0
        self.t = 0
        self.next_word = 0
        # short history of the best paths, so a word is judged on the path that won,
        # not on whatever looked best while it was being recited
        self.W = 256
        self.back = np.zeros((self.W, S), dtype=np.int32)
        self.good = np.zeros((self.W, S), dtype=np.float32)

    def _judge(self, s_end: int, upto_word: int) -> List[WordEvent]:
        """Backtrace the best path from state s_end at frame t-1 and judge words next_word..upto_word."""
        first = self.first_blank[self.next_word]
        seen = np.zeros(self.n_words, dtype=np.int32)
        gsum = np.zeros(self.n_words)
        st, tt = s_end, self.t - 1
        while tt >= 0 and tt > self.t - 1 - self.W and st >= first:
            w = self.word_of_state[st]
            if st % 2 == 1 and w >= 0:
                seen[w] += 1
                gsum[w] += self.good[tt % self.W, st]
            st = int(self.back[tt % self.W, st])
            tt -= 1
        ev = []
        for k in range(self.next_word, upto_word + 1):
            skipped = seen[k] == 0
            g = float(gsum[k] / seen[k]) if seen[k] else float("-inf")
            ev.append(WordEvent(k, self.t - 1, g, (not skipped) and g >= self.ok_threshold, bool(skipped)))
        self.next_word = upto_word + 1
        return ev

    def push(self, logp: np.ndarray) -> List[WordEvent]:
        """logp [C,V] log-probs of the new frames. Returns words completed in these frames."""
        events: List[WordEvent] = []
        S = len(self.ext)
        idx = np.arange(S)
        for row in logp:
            emit = row[self.ext].copy()
            best_free = float(row.max())
            emit[0::2] = np.maximum(emit[0::2], best_free + self.garbage)      # absorb unexpected speech
            d = self.delta
            p1 = np.concatenate([[NEG], d[:-1]])
            p2 = np.where(self.skip_ok, np.concatenate([[NEG, NEG], d[:-2]]), NEG)
            cand = np.stack([d, p1, p2])
            arg = cand.argmax(0)
            src = idx - arg
            best = cand.max(0)
            # skip a whole word: from the blank (or last phoneme) before word w to the start of word w+1
            for w in range(max(0, self.next_word - 1), min(self.n_words - 1, self.next_word + 2)):
                a, b = self.first_blank[w], self.first_blank[w + 1]
                fa = a - 1 if (a > 0 and d[a - 1] > d[a]) else a
                v = d[fa] + self.skip_penalty
                for tgt in (b, b + 1):
                    if v > best[tgt]:
                        best[tgt], src[tgt] = v, fa
            new = best + emit
            new -= new.max()
            self.delta = new
            slot = self.t % self.W
            self.back[slot] = src
            self.good[slot] = row[self.ext] - best_free
            self.t += 1
            s = int(new.argmax())
            # every word whose last phoneme lies behind the best state is done
            k = self.next_word
            while k < self.n_words and s > self.last_state[k]:
                k += 1
            if k > self.next_word:
                events += self._judge(s, k - 1)
        return events

    def finish(self) -> List[WordEvent]:
        """Call when the reciter stops: the last word ends without a following frame."""
        s = int(self.delta.argmax())
        k = self.next_word
        while k < self.n_words and s >= self.last_state[k]:
            k += 1
        return self._judge(s, k - 1) if k > self.next_word else []
