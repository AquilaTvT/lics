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

from heapq import heapify, heappop, heappush
from typing import Dict, Iterable, List, Mapping, Tuple

from .bpe import BPE, Step
from .words import canonical_pattern, is_primitive, lyndon_rotation, primitive_root, reduce_necklace


def _apply_periodic(neck: List[str], step: Step) -> List[str]:
    """Rewrite one period, cutting at an edge no merge can cross."""
    cut = next(i for i, token in enumerate(neck) if (neck[i - 1], token) not in step.pairs)
    return BPE.apply_step(neck[cut:] + neck[:cut], step)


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
    neck = reduce_necklace(list(rho))
    e, last, live = 1, -1, []
    while True:
        pairs = ((neck[i - 1], token) for i, token in enumerate(neck))
        best = bpe.next_rank(pairs, last)
        if best is None:
            return neck, e, live
        step = bpe.steps[best]
        if len(neck) == 1:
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


def _isolated_pair(word, identifiers, products):
    """Parse a target using the fresh single-pair rules accumulated so far."""
    tokens = [identifiers[c] for c in word]
    size = len(tokens)
    previous = list(range(-1, size - 1))
    following = list(range(1, size + 1))
    heap = []
    for left in range(size - 1):
        target = products.get((tokens[left], tokens[left + 1]))
        if target is not None:
            heap.append((target, left, left + 1))
    heapify(heap)
    count = size
    while heap:
        target, left, right = heappop(heap)
        if following[left] != right or products.get((tokens[left], tokens[right])) != target:
            continue
        tokens[left], tokens[right] = target, -1
        before, after = previous[left], following[right]
        following[left] = after
        if after < size:
            previous[after] = left
        count -= 1
        for i, j in ((before, left), (left, after)):
            if i >= 0 and j < size:
                successor = products.get((tokens[i], tokens[j]))
                if successor is not None:
                    heappush(heap, (successor, i, j))
    if count == 2:
        return tokens[0], tokens[following[0]]
    return None


def productive_normal_form(bpe: BPE) -> BPE:
    """Return an equivalent ordered schedule with one productive pair per pass.

    Parsing a target in isolation identifies its only possible reachable split.
    Product IDs increase with rank, so the heap in _isolated_pair processes
    the least-ranked available pair and breaks ties at the leftmost position.
    """
    labels = list(bpe.alphabet)
    identifiers = {token: i for i, token in enumerate(labels)}
    products = {}
    steps = []
    for step in bpe.steps:
        if step.target in identifiers:
            continue
        pair = _isolated_pair(step.target, identifiers, products)
        if pair is None:
            continue
        operands = labels[pair[0]], labels[pair[1]]
        if operands in step.pairs:
            identifier = len(labels)
            products[pair] = identifier
            labels.append(step.target)
            identifiers[step.target] = identifier
            steps.append(Step(step.target, frozenset({operands})))
    return BPE(bpe.alphabet, steps)


def productive_spectrum(bpe: BPE) -> Dict[str, int]:
    """Compute the spectrum from the reachable splits of the targets (Algorithm 1)."""
    spectrum = {}
    for step in productive_normal_form(bpe).steps:
        operand = step.self_operand()
        if operand is not None:
            pattern, _ = canonical_pattern(operand)
            spectrum[pattern] = 2 * spectrum.get(pattern, 1)
    return spectrum


def synthesize_spectrum(alphabet: Iterable[str], spectrum: Mapping[str, int]) -> BPE:
    """Realise dyadic moduli indexed by least rotations of primitive words.

    An omitted entry has modulus one. Each returned pass merges one pair into
    a fresh token. A target of modulus M uses exactly log2(M) self-merges.
    """
    letters = tuple(dict.fromkeys(alphabet))
    if not letters or any(not isinstance(a, str) or len(a) != 1 for a in letters):
        raise ValueError("the alphabet must consist of one or more single characters")
    letter_set = set(letters)
    for pattern, modulus in spectrum.items():
        if (not isinstance(pattern, str) or not set(pattern) <= letter_set
                or not is_primitive(pattern) or lyndon_rotation(pattern) != pattern):
            raise ValueError("each pattern must be a least primitive rotation over the alphabet")
        if type(modulus) is not int or modulus < 1 or modulus & (modulus - 1):
            raise ValueError("each modulus must be a positive integer power of two")

    schedule = BPE(letters)
    for pattern, modulus in sorted(spectrum.items()):
        if modulus == 1:
            continue
        # Use the pass-by-pass scan because the schedule is still growing.
        neck, _, _ = steady_state(schedule, pattern)
        while len(neck) > 1:
            left, right = next((neck[i - 1], token) for i, token in enumerate(neck)
                               if neck[i - 1] != token)
            step = Step(left + right, frozenset({(left, right)}))
            schedule.steps.append(step)
            neck = _apply_periodic(neck, step)
        token = neck[0]
        for _ in range(modulus.bit_length() - 1):
            doubled = token + token
            schedule.steps.append(Step(doubled, frozenset({(token, token)})))
            token = doubled
    return schedule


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
