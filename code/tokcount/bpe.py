"""Byte-pair encoding as a cascade of merge passes.

A merge schedule is a sequence of steps.  Step i carries a target token t_i and a
set P_i of ordered pairs (x, y) of earlier tokens with x + y = t_i.  Encoding a
word runs the steps in order; step i scans the current token sequence from left
to right and replaces every adjacent occurrence of a pair from P_i by t_i,
skipping over a pair once it has been merged (leftmost-first, non-overlapping).

Two schedules occur in practice:

* pair-rank (Sennrich et al.; Hugging Face ``merges``): P_i = {(u_i, v_i)};
* token-rank (tiktoken, SentencePiece-BPE): P_i = every split of t_i into two
  vocabulary tokens.

``encode`` implements the pass semantics; ``encode_reference`` implements the
usual priority-queue loop (repeatedly merge the leftmost adjacent pair of least
rank).  On well-formed schedules the two agree; tests/test_bpe.py checks this on
random schedules and experiments/e2_production.py checks it against tiktoken.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

Pair = Tuple[str, str]


@dataclass
class Step:
    target: str
    pairs: FrozenSet[Pair]

    @property
    def is_self_merge(self) -> bool:
        """True when t = x + x for some x with (x, x) in the pair set."""
        return any(x == y for (x, y) in self.pairs)

    def self_operand(self) -> Optional[str]:
        for (x, y) in self.pairs:
            if x == y:
                return x
        return None


@dataclass
class BPE:
    alphabet: Tuple[str, ...]
    steps: List[Step] = field(default_factory=list)

    # ------------------------------------------------------------------ build
    @classmethod
    def from_merges(cls, alphabet: Iterable[str], merges: Sequence[Pair]) -> "BPE":
        """Pair-rank schedule from an ordered merge list."""
        alphabet = tuple(dict.fromkeys(alphabet))
        steps = [Step(u + v, frozenset({(u, v)})) for (u, v) in merges]
        return cls(alphabet, steps)

    @classmethod
    def from_token_ranks(cls, alphabet: Iterable[str], tokens_in_rank_order: Sequence[str]) -> "BPE":
        """Token-rank schedule: every multi-character token, all of its two-token splits."""
        alphabet = tuple(dict.fromkeys(alphabet))
        vocab = set(alphabet)
        steps = []
        for t in tokens_in_rank_order:
            if len(t) < 2:
                vocab.add(t)
                continue
            splits = frozenset((t[:k], t[k:]) for k in range(1, len(t))
                               if t[:k] in vocab and t[k:] in vocab)
            if splits:
                steps.append(Step(t, splits))
            vocab.add(t)
        return cls(alphabet, steps)

    @property
    def vocab(self) -> List[str]:
        v = list(self.alphabet)
        seen = set(v)
        for s in self.steps:
            if s.target not in seen:
                v.append(s.target)
                seen.add(s.target)
        return v

    @property
    def max_token_length(self) -> int:
        return max(len(t) for t in self.vocab)

    # --------------------------------------------------------------- encoding
    @staticmethod
    def apply_step(tokens: Sequence[str], step: Step) -> List[str]:
        out: List[str] = []
        i, n = 0, len(tokens)
        pairs = step.pairs
        while i < n:
            if i + 1 < n and (tokens[i], tokens[i + 1]) in pairs:
                out.append(step.target)
                i += 2
            else:
                out.append(tokens[i])
                i += 1
        return out

    def encode(self, word: str, upto: Optional[int] = None) -> List[str]:
        """Pass semantics; ``upto`` stops after that many steps."""
        toks = list(word)
        for step in self.steps[: (len(self.steps) if upto is None else upto)]:
            if len(toks) < 2:
                break
            toks = self.apply_step(toks, step)
        return toks

    def encode_fast(self, word: str) -> List[str]:
        """Pass semantics, skipping steps that have nothing to merge.

        Steps are applied in increasing order; a step is applied only if one of its
        pairs occurs, and never again afterwards.  This equals ``encode`` but runs in
        time proportional to the number of steps that actually fire."""
        if not hasattr(self, "_rank"):
            self._rank = {}
            for r, st in enumerate(self.steps):
                for pr in st.pairs:
                    self._rank.setdefault(pr, r)
        toks, last = list(word), -1
        while len(toks) > 1:
            best = None
            for i in range(len(toks) - 1):
                r = self._rank.get((toks[i], toks[i + 1]))
                if r is not None and r > last and (best is None or r < best):
                    best = r
            if best is None:
                break
            toks = self.apply_step(toks, self.steps[best])
            last = best
        return toks

    def encode_reference(self, word: str) -> List[str]:
        """Priority-queue semantics: merge the leftmost adjacent pair of least rank."""
        rank: Dict[Pair, int] = {}
        for r, s in enumerate(self.steps):
            for p in s.pairs:
                rank.setdefault(p, r)
        toks = list(word)
        while True:
            best = None
            for i in range(len(toks) - 1):
                r = rank.get((toks[i], toks[i + 1]))
                if r is not None and (best is None or r < best[0]):
                    best = (r, i)
            if best is None:
                return toks
            _, i = best
            toks[i:i + 2] = [toks[i] + toks[i + 1]]


class BPEStream:
    """The schedule as a cascade of sequential transducers (one per step).

    The state of step i is the pending token it holds (``''`` when idle).  A step
    holds a token x whenever x is the left member of one of its pairs and the next
    token has not been read yet.
    """

    def __init__(self, bpe: BPE):
        self.bpe = bpe
        self.alphabet = list(bpe.alphabet)
        self.left = [frozenset(x for (x, _) in s.pairs) for s in bpe.steps]
        self.init = tuple("" for _ in bpe.steps)

    def _feed(self, i: int, pend: str, t: str):
        step = self.bpe.steps[i]
        if pend and (pend, t) in step.pairs:
            return "", [step.target]
        out = [pend] if pend else []
        if t in self.left[i]:
            return t, out
        out.append(t)
        return "", out

    def step(self, state, a: str):
        state = list(state)
        toks = [a]
        for i in range(len(state)):
            nxt: List[str] = []
            for t in toks:
                state[i], o = self._feed(i, state[i], t)
                nxt.extend(o)
            toks = nxt
            if not toks:
                break
        return tuple(state), tuple(toks)

    def final(self, state):
        state = list(state)
        toks: List[str] = []
        for i in range(len(state)):
            nxt: List[str] = []
            for t in toks:
                state[i], o = self._feed(i, state[i], t)
                nxt.extend(o)
            if state[i]:
                nxt.append(state[i])
                state[i] = ""
            toks = nxt
        return tuple(toks)
