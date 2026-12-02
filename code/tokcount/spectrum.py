"""Steady states of BPE on periodic words and the 2-adic counting spectrum.

For a primitive word rho, the steady state of a schedule on the bi-infinite word
...rho rho rho... is the periodic token sequence that the schedule produces in the
interior of long runs.  We track it as a necklace (one period, up to rotation)
together with e, the number of copies of rho that one period spells.

Pass i changes the necklace as follows (stability lemma in the paper):

* if the necklace is a single token x and (x, x) is one of the pairs of step i,
  the step pairs up the unbounded run x x x ...; the necklace becomes [t_i] and
  e doubles.  We call step i *live* for rho;
* otherwise every run that the step can touch has bounded length, the step acts
  the same way in every period, and e is unchanged.

The spectrum of the schedule maps each pattern rho (Lyndon representative)
with at least one live step to 2^(number of live steps).  Everything here is
polynomial in the size of the schedule.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from .bpe import BPE, Step
from .words import canonical_pattern, primitive_root, reduce_necklace


def _apply_periodic(neck: List[str], step: Step, copies: int = 8) -> List[str]:
    seq = neck * copies
    out = BPE.apply_step(seq, step)
    # the interior of `out` is periodic; read one period off its middle
    lo, hi = len(out) // 4, 3 * len(out) // 4
    mid = out[lo:hi]
    for d in range(1, len(mid) + 1):
        if all(mid[k] == mid[k + d] for k in range(len(mid) - d)):
            return reduce_necklace(mid[:d])
    return reduce_necklace(mid)


def steady_state(bpe: BPE, rho: str, upto: int = None) -> Tuple[List[str], int, List[int]]:
    """Return (necklace, e, live_steps) for the pattern rho after `upto` steps."""
    assert primitive_root(rho) == rho, "pattern must be primitive"
    neck = list(rho)
    neck = reduce_necklace(neck)
    e = 1
    live: List[int] = []
    steps = bpe.steps if upto is None else bpe.steps[:upto]
    for i, step in enumerate(steps):
        if len(neck) == 1:
            x = neck[0]
            if (x, x) in step.pairs:
                neck = [step.target]
                e *= 2
                live.append(i)
            continue
        # fast exit: a step whose pairs never occur in the necklace leaves it unchanged
        m = len(neck)
        if not any((neck[k], neck[(k + 1) % m]) in step.pairs for k in range(m)):
            continue
        neck = _apply_periodic(neck, step)
    return neck, e, live


def steady_state_fast(bpe: BPE, rho: str) -> Tuple[List[str], int, List[int]]:
    """Same result as ``steady_state`` but jumps directly to the next step that has
    a pair in the current necklace (useful for vocabularies with 10^5 merges)."""
    if not hasattr(bpe, "_rank"):
        bpe._rank = {}
        for r, st in enumerate(bpe.steps):
            for pr in st.pairs:
                bpe._rank.setdefault(pr, r)
    rank = bpe._rank
    neck = reduce_necklace(list(rho))
    e, last, live = 1, -1, []
    while True:
        m = len(neck)
        best = None
        for k in range(m):
            r = rank.get((neck[k], neck[(k + 1) % m]))
            if r is not None and r > last and (best is None or r < best):
                best = r
        if best is None:
            return neck, e, live
        step = bpe.steps[best]
        if m == 1:
            neck, e = [step.target], 2 * e
            live.append(best)
        else:
            neck = _apply_periodic(neck, step)
        last = best


def candidate_patterns(bpe: BPE) -> List[str]:
    pats = set()
    for s in bpe.steps:
        x = s.self_operand()
        if x is not None:
            pats.add(canonical_pattern(x)[0])
    return sorted(pats)


def bpe_spectrum(bpe: BPE) -> Dict[str, int]:
    """Pattern (Lyndon word) -> modulus 2^(number of live self-merges)."""
    spec = {}
    for rho in candidate_patterns(bpe):
        _, e, live = steady_state_fast(bpe, rho)
        if live:
            spec[rho] = e
    return spec


def live_steps(bpe: BPE) -> List[Tuple[int, str]]:
    """All (step index, pattern) pairs that are live."""
    res = []
    for rho in candidate_patterns(bpe):
        _, _, live = steady_state(bpe, rho)
        res.extend((i, rho) for i in live)
    return sorted(res)


def is_counter_free(bpe: BPE) -> bool:
    """Structure theorem (c): the tokenizer is counter-free iff no self-merge is live."""
    return not bpe_spectrum(bpe)


def predicted_run_modulus(spec: Dict[str, int], pattern: str) -> int:
    """Period of n -> tokenization of (pattern)^n predicted by the spectrum.

    For pattern = rho'^k with rho' conjugate to rho the answer is M_rho / gcd(M_rho, k).
    """
    from math import gcd
    rho, k = canonical_pattern(pattern)
    M = spec.get(rho, 1)
    return M // gcd(M, k)


# ---------------------------------------------------------------- run positions
def chain_index(word: str, rho: str) -> Dict[int, int]:
    """For every start p of an occurrence of rho, the number of occurrences
    p - |rho|, p - 2|rho|, ... immediately preceding it (the predicate RunPos)."""
    L = len(rho)
    occ = [word.startswith(rho, p) for p in range(len(word))]
    J: Dict[int, int] = {}
    for p in range(len(word)):
        if occ[p]:
            J[p] = J[p - L] + 1 if p - L >= 0 and occ[p - L] else 0
    return J
