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


def group_name(order: int, abelian: bool, cyclic: bool, elem_orders: Counter) -> str:
    if order == 1:
        return "1"
    if cyclic:
        return "Z%d" % order
    if abelian:
        # invariant factors from element-order statistics are enough for the small cases we meet
        if order == 4:
            return "Z2xZ2"
        return "abelian(%d)" % order
    table = {6: "S3", 8: "D4" if elem_orders[2] == 5 else "Q8", 10: "D5", 12: "A4" if elem_orders[6] == 0 and elem_orders[2] == 3 else "D6/Dic3",
             24: "S4" if elem_orders[4] == 6 and elem_orders[3] == 8 else "order24", 60: "A5" if elem_orders[5] == 24 else "order60",
             120: "S5"}
    return table.get(order, "nonabelian(%d)" % order)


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
        def mul(p, q):
            return tuple(q[i] for i in p)
        abelian = all(mul(p, q) == mul(q, p) for p in perms for q in perms) if order <= 200 else False
        cyclic = max(ords) == order
        exponent = 1
        for o in ords:
            exponent = exponent * o // gcd(exponent, o)
        res.append(GroupInfo(order, abelian, cyclic, exponent,
                             group_name(order, abelian, cyclic, ords), len(img)))
    return res


def nontrivial_groups(M) -> List[GroupInfo]:
    return [g for g in maximal_subgroups(M) if g.order > 1]
