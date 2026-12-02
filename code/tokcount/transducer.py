"""Subsequential transducers built from streaming tokenizers.

A streaming tokenizer exposes ``alphabet``, ``init``, ``step(state, a) ->
(state', outputs)`` and ``final(state) -> outputs``.  ``explore`` enumerates the
reachable part; ``minimal`` makes it onward (outputs emitted as early as
possible) and merges equivalent states, giving the canonical minimal
subsequential transducer of the tokenization function.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, Hashable, List, Sequence, Tuple


@dataclass
class Explored:
    states: List[Hashable]
    delta: Dict[Tuple[Hashable, str], Hashable]
    out: Dict[Tuple[Hashable, str], Tuple[str, ...]]
    fin: Dict[Hashable, Tuple[str, ...]]
    alphabet: List[str]


def explore(stream, max_states: int = 200000) -> Explored:
    index = {stream.init: 0}
    order = [stream.init]
    delta, out = {}, {}
    queue = deque([stream.init])
    while queue:
        s = queue.popleft()
        for a in stream.alphabet:
            t, o = stream.step(s, a)
            if t not in index:
                index[t] = len(order)
                order.append(t)
                queue.append(t)
                if len(order) > max_states:
                    raise RuntimeError("state space too large")
            delta[(s, a)] = t
            out[(s, a)] = tuple(o)
    fin = {s: tuple(stream.final(s)) for s in order}
    return Explored(order, delta, out, fin, list(stream.alphabet))


def _lcp(seqs: Sequence[Tuple[str, ...]]) -> Tuple[str, ...]:
    first = seqs[0]
    k = min(len(s) for s in seqs)
    i = 0
    while i < k and all(s[i] == first[i] for s in seqs):
        i += 1
    return first[:i]


@dataclass
class Minimal:
    n: int                                   # number of states
    init: int
    trans: Dict[str, Tuple[int, ...]]        # letter -> successor of each state
    out: Dict[str, Tuple[Tuple[str, ...], ...]]
    fin: Tuple[Tuple[str, ...], ...]
    init_output: Tuple[str, ...]


def minimal(stream) -> Minimal:
    ex = explore(stream)
    A, S = ex.alphabet, ex.states
    # P(s) = longest common prefix of every complete output from s (greatest fixed point)
    P = {s: ex.fin[s] for s in S}
    changed = True
    while changed:
        changed = False
        for s in S:
            cand = [P[s]] + [ex.out[(s, a)] + P[ex.delta[(s, a)]] for a in A]
            new = _lcp(cand)
            if new != P[s]:
                P[s] = new
                changed = True

    def strip(prefix, seq):
        assert seq[:len(prefix)] == prefix
        return seq[len(prefix):]

    out2 = {(s, a): strip(P[s], ex.out[(s, a)] + P[ex.delta[(s, a)]]) for s in S for a in A}
    fin2 = {s: strip(P[s], ex.fin[s]) for s in S}
    # Moore-style partition refinement
    cls = {s: fin2[s] for s in S}
    ncls = len(set(cls.values()))
    while True:
        sig = {s: (cls[s], tuple((out2[(s, a)], cls[ex.delta[(s, a)]]) for a in A)) for s in S}
        ids: Dict = {}
        new = {s: ids.setdefault(sig[s], len(ids)) for s in S}
        if len(ids) == ncls:
            cls = new
            break
        cls, ncls = new, len(ids)
    n = ncls
    rep: List = [None] * n
    for s in S:
        if rep[cls[s]] is None:
            rep[cls[s]] = s
    trans = {a: tuple(cls[ex.delta[(rep[q], a)]] for q in range(n)) for a in A}
    outs = {a: tuple(out2[(rep[q], a)] for q in range(n)) for a in A}
    fins = tuple(fin2[rep[q]] for q in range(n))
    return Minimal(n, cls[S[0]], trans, outs, fins, P[S[0]])


def run(m: Minimal, word: str) -> Tuple[str, ...]:
    """Evaluate the minimal transducer (used in tests to check it computes the tokenizer)."""
    q, res = m.init, list(m.init_output)
    for a in word:
        res.extend(m.out[a][q])
        q = m.trans[a][q]
    res.extend(m.fin[q])
    return tuple(res)
