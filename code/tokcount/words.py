"""Combinatorics on words used throughout: primitive roots, conjugacy, necklaces."""

from typing import Sequence, Tuple, TypeVar

T = TypeVar("T")


def primitive_root(s: Sequence[T]) -> Sequence[T]:
    """Shortest u with s = u^k (k >= 1).  Works for strings and tuples/lists."""
    n = len(s)
    if n < 2:
        return s
    border = [0] * n
    for i in range(1, n):
        j = border[i - 1]
        while j and s[i] != s[j]:
            j = border[j - 1]
        if s[i] == s[j]:
            j += 1
        border[i] = j
    period = n - border[-1]
    return s[:period] if n % period == 0 else s


def is_primitive(s: Sequence[T]) -> bool:
    return len(s) > 0 and len(primitive_root(s)) == len(s)


def lyndon_rotation(s: str) -> str:
    """Lexicographically least rotation (canonical representative of the conjugacy class)."""
    n = len(s)
    doubled = s + s
    left, right, offset = 0, 1, 0
    while left < n and right < n and offset < n:
        a, b = doubled[left + offset], doubled[right + offset]
        if a == b:
            offset += 1
            continue
        # The losing start and its next offset starts all have smaller competitors.
        if a > b:
            left += offset + 1
            if left == right:
                left += 1
        else:
            right += offset + 1
            if left == right:
                right += 1
        offset = 0
    start = min(left, right)
    return doubled[start:start + n]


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
