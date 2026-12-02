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
rank).  When every step introduces a fresh token the two agree; tests/test_core.py checks this on
random schedules and experiments/e2b_semantics.py checks it against tiktoken.
"""

from __future__ import annotations

from bisect import bisect_right
from functools import cached_property
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

Pair = Tuple[str, str]


def binary_priority_code(code: Iterable[str]) -> Tuple[Dict[str, str], List[Pair]]:
    """Return a binary character encoding and priority merges for a finite prefix code.

    The seed pair (0,1) has lowest priority. Every higher rule extends a trie
    prefix by one bit, starting with 01 + 1. The list has one forward reference.
    """
    code = sorted(set(code))
    if not code or any(not word for word in code):
        raise ValueError("the code must contain one or more nonempty words")
    if any(b.startswith(a) for a, b in zip(code, code[1:])):
        raise ValueError("codewords must be prefix-free")
    letters = sorted({char for word in code for char in word})
    width = max(1, (len(letters) - 1).bit_length())
    encoding = {char: "011" + format(i, f"0{width}b") for i, char in enumerate(letters)}
    prefixes = set()
    for word in code:
        encoded = "".join(encoding[char] for char in word)
        prefixes.update(encoded[:i] for i in range(3, len(encoded) + 1))
    merges = [(prefix[:-1], prefix[-1]) for prefix in sorted(prefixes, key=lambda p: (len(p), p))]
    merges.append(("0", "1"))
    return encoding, merges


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

    @cached_property
    def _pair_ranks(self) -> Dict[Pair, List[int]]:
        ranks = {}
        for rank, step in enumerate(self.steps):
            for pair in step.pairs:
                ranks.setdefault(pair, []).append(rank)
        return ranks

    def next_rank(self, pairs: Iterable[Pair], after: int) -> Optional[int]:
        """First later pass applicable to at least one of the given adjacencies."""
        best = None
        for pair in pairs:
            ranks = self._pair_ranks.get(pair, ())
            i = bisect_right(ranks, after)
            if i < len(ranks) and (best is None or ranks[i] < best):
                best = ranks[i]
        return best

    def encode_fast(self, word: str) -> List[str]:
        """Pass semantics, skipping steps with no matching pair."""
        toks, last = list(word), -1
        while len(toks) > 1:
            rank = self.next_rank(zip(toks, toks[1:]), last)
            if rank is None:
                break
            toks = self.apply_step(toks, self.steps[rank])
            last = rank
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
