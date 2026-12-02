"""Transition monoids of finite transducers, aperiodicity and maximal subgroups.

Transformations of {0..n-1} are tuples f with f[q] = image of q.  Words act on
the right: the transformation of uv is "first u, then v", i.e. compose(f, g)[q]
= g[f[q]].
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from math import gcd
from typing import Dict, List, Sequence, Tuple

Transf = Tuple[int, ...]


def compose(f: Transf, g: Transf) -> Transf:
    return tuple(g[x] for x in f)


def generate(gens: Dict[str, Transf], n: int, limit: int = 500000,
             with_words: bool = False):
    """BFS closure of the generators; returns a set (or a dict element -> shortest word)."""
    ident = tuple(range(n))
    words = {ident: ""}
    queue = deque([ident])
    letters = sorted(gens)
    while queue:
        f = queue.popleft()
        for a in letters:
            h = compose(f, gens[a])
            if h not in words:
                words[h] = words[f] + a
                if len(words) > limit:
                    raise RuntimeError("monoid larger than limit")
                queue.append(h)
    return words if with_words else set(words)


def index_and_period(f: Transf) -> Tuple[int, int]:
    """Least i, p >= 1 with f^(i+p) = f^i."""
    seen = {}
    cur, k = f, 1
    while cur not in seen:
        seen[cur] = k
        cur, k = compose(cur, f), k + 1
    return seen[cur], k - seen[cur]


def is_aperiodic(M) -> bool:
    return all(index_and_period(f)[1] == 1 for f in M)


def _kernel(f: Transf) -> Tuple[int, ...]:
    d: Dict[int, int] = {}
    return tuple(d.setdefault(x, len(d)) for x in f)


@dataclass
class GroupInfo:
    order: int
    abelian: bool
    cyclic: bool
    exponent: int
    name: str
    degree: int          # size of the image the group permutes


def _perm_order(p: Sequence[int]) -> int:
    seen, o = set(), 1
    for i in range(len(p)):
        if i in seen:
            continue
        j, c = i, 0
        while j not in seen:
            seen.add(j)
            j, c = p[j], c + 1
        o = o * c // gcd(o, c)
    return o


def _is_abelian(perms):
    """Build a commuting generating set, stopping at the first noncommuting pair."""
    identity = tuple(range(len(perms[0])))
    subgroup = {identity}
    generators = []
    for g in perms:
        if g in subgroup:
            continue
        if any(compose(g, h) != compose(h, g) for h in generators):
            return False
        generators.append(g)
        old_subgroup = tuple(subgroup)
        power = g
        while power not in subgroup:
            subgroup.update(compose(h, power) for h in old_subgroup)
            power = compose(power, g)
    return True


def _acts_as_s4(perms):
    """Certify S4 by its conjugation action on the four subgroups of order 3."""
    threes = {frozenset((g, compose(g, g))) for g in perms if _perm_order(g) == 3}
    if len(threes) != 4:
        return False
    pairs = list(threes)
    actions = set()
    for g in perms:
        inverse = [0] * len(g)
        for i, image in enumerate(g):
            inverse[image] = i
        images = []
        for pair in pairs:
            conjugate = frozenset(compose(compose(inverse, h), g) for h in pair)
            images.append(pairs.index(conjugate))
        actions.add(tuple(images))
    return len(actions) == 24


def group_name(order: int, abelian: bool, cyclic: bool, elem_orders: Counter, perms=()) -> str:
    if order == 1:
        return "1"
    if cyclic:
        return "Z%d" % order
    if abelian:
        return "Z2xZ2" if order == 4 else "abelian(%d)" % order
    if order == 6:
        return "S3"  # unique nonabelian group of order six
    if order == 8:
        return "D4" if elem_orders[2] == 5 else "Q8"
    if order == 10:
        return "D5"
    if order == 12 and elem_orders[3] == 8:
        return "A4"
    if order == 24 and _acts_as_s4(perms):
        return "S4"
    # A faithful action on five moved points identifies S5 (order 120)
    # or its unique index-two subgroup A5 (order 60).
    if order in (60, 120) and perms:
        moved = {i for g in perms for i, image in enumerate(g) if image != i}
        if len(moved) == 5:
            return "S5" if order == 120 else "A5"
    return "nonabelian(%d)" % order


def maximal_subgroups(M) -> List[GroupInfo]:
    """One GroupInfo per maximal subgroup (H-class of an idempotent) of M."""
    buckets: Dict[Tuple, List[Transf]] = {}
    for f in M:
        key = (tuple(sorted(set(f))), _kernel(f))
        buckets.setdefault(key, []).append(f)
    res = []
    for key, H in buckets.items():
        idem = [f for f in H if compose(f, f) == f]
        if not idem:
            continue
        img = key[0]
        pos = {x: i for i, x in enumerate(img)}
        perms = [tuple(pos[f[x]] for x in img) for f in H]
        order = len(perms)
        ords = Counter(_perm_order(p) for p in perms)
        if order <= 1:
            res.append(GroupInfo(1, True, True, 1, "1", len(img)))
            continue
        cyclic = max(ords) == order
        abelian = cyclic or _is_abelian(perms)
        exponent = 1
        for o in ords:
            exponent = exponent * o // gcd(exponent, o)
        res.append(GroupInfo(order, abelian, cyclic, exponent,
                             group_name(order, abelian, cyclic, ords, perms), len(img)))
    return res


def nontrivial_groups(M) -> List[GroupInfo]:
    return [g for g in maximal_subgroups(M) if g.order > 1]
