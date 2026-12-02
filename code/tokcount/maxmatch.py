"""Greedy longest-match segmentation (the core of WordPiece and of added-token matching).

At every position the tokenizer emits the longest vocabulary token that is a
prefix of the remaining input.  Streaming implementation: keep the pending
buffer as long as it is a prefix of some token; once it is not, emit the longest
token prefix of the buffer and reprocess the rest.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple


class MaxMatch:
    def __init__(self, vocab: Iterable[str], alphabet: Iterable[str]):
        self.alphabet = tuple(dict.fromkeys(alphabet))
        self.vocab = set(vocab) | set(self.alphabet)
        self.maxlen = max(len(t) for t in self.vocab)
        self._prefixes = {t[:k] for t in self.vocab for k in range(1, len(t) + 1)}
        self.init = ""

    def encode(self, word: str) -> List[str]:
        out, i, n = [], 0, len(word)
        while i < n:
            for k in range(min(self.maxlen, n - i), 0, -1):
                if word[i:i + k] in self.vocab:
                    out.append(word[i:i + k])
                    i += k
                    break
            else:  # unreachable: single characters are tokens
                raise ValueError(word[i])
        return out

    # ---------------------------------------------------- streaming interface
    def _longest_prefix(self, buf: str) -> str:
        for k in range(len(buf), 0, -1):
            if buf[:k] in self.vocab:
                return buf[:k]
        raise ValueError(buf)

    def step(self, state: str, a: str) -> Tuple[str, Tuple[str, ...]]:
        buf, out = state + a, []
        while buf and buf not in self._prefixes:
            t = self._longest_prefix(buf)
            out.append(t)
            buf = buf[len(t):]
        return buf, tuple(out)

    def final(self, state: str) -> Tuple[str, ...]:
        buf, out = state, []
        while buf:
            t = self._longest_prefix(buf)
            out.append(t)
            buf = buf[len(t):]
        return tuple(out)


def permutation_vocabulary(n: int, generators: Dict[str, Sequence[int]],
                           tail_letters: str) -> Tuple[List[str], str]:
    """Vocabulary that makes greedy longest match simulate a permutation group.

    ``generators`` maps a fresh letter g to a permutation sigma of {1..n}, given as
    the tuple (sigma(1), ..., sigma(n)).  With tail T = t_1...t_n the block word
    g T moves the pending buffer t_{n-j+1}...t_n (state j) to state sigma(j),
    emitting the single token X_{j,g} = t_{n-j+1}...t_n g t_1...t_{n-sigma(j)}.
    Returns (vocabulary, alphabet).
    """
    assert len(tail_letters) == n
    vocab = []
    for g, sig in generators.items():
        assert len(g) == 1 and g not in tail_letters
        for j in range(1, n + 1):
            vocab.append(tail_letters[n - j:] + g + tail_letters[: n - sig[j - 1]])
    alphabet = tail_letters + "".join(generators)
    return vocab, alphabet


def block_action(mm: MaxMatch, state: str, block: str) -> Tuple[str, Tuple[str, ...]]:
    out: List[str] = []
    for c in block:
        state, o = mm.step(state, c)
        out.extend(o)
    return state, tuple(out)
