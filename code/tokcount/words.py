"""Combinatorics on words used throughout: primitive roots, conjugacy, necklaces."""

from typing import Sequence, Tuple, TypeVar

T = TypeVar("T")


def primitive_root(s: Sequence[T]) -> Sequence[T]:
    """Shortest u with s = u^k (k >= 1).  Works for strings and tuples/lists."""
    n = len(s)
    for d in range(1, n + 1):
        if n % d == 0 and all(s[i] == s[i % d] for i in range(n)):
            return s[:d]
    return s


def is_primitive(s: Sequence[T]) -> bool:
    return len(s) > 0 and len(primitive_root(s)) == len(s)


def lyndon_rotation(s: str) -> str:
    """Lexicographically least rotation (canonical representative of the conjugacy class)."""
    if not s:
        return s
    return min(s[i:] + s[:i] for i in range(len(s)))


def canonical_pattern(s: str) -> Tuple[str, int]:
    """Return (rho, k) with s = rho'^k for a conjugate rho' of rho, rho the Lyndon representative.

    Run-length moduli are invariant under conjugation of the pattern, so we index
    patterns by the Lyndon word of their primitive root.
    """
    r = primitive_root(s)
    return lyndon_rotation(r), len(s) // len(r)


def reduce_necklace(g: Sequence[T]) -> list:
    """Primitive period of a cyclic sequence (as a list)."""
    return list(primitive_root(list(g)))


def necklace_equal(g: Sequence[T], h: Sequence[T]) -> bool:
    """Equality of cyclic sequences up to rotation."""
    if len(g) != len(h):
        return False
    gg = list(g) + list(g)
    h = list(h)
    return any(gg[i:i + len(h)] == h for i in range(len(g)))
