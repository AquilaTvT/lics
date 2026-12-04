"""E1f: the moduli of the two letters over all small schedules.

For every pair-rank schedule over {a, b} with fresh targets and one to five steps
(the 308,816 schedules of E1a), compute the spectrum with the reachable-pair
algorithm (Algorithm 1; E1a checks it against the necklace computation on these
same schedules) and record the moduli M_S(a) = 2^i and M_S(b) = 2^j.

The realisation theorem predicts the outcome exactly: a schedule with k steps has
i + j <= k, since each doubling needs its own self-merge, and every pair with
i + j <= k occurs. With i + j = k all steps are doublings of a or of b, so these
schedules are the C(k, i) interleavings of the two doubling chains.

Output: data/e1f_moduli.csv with columns k, log2_a, log2_b, schedules.
Usage:  python experiments/e1f_moduli.py [--K 5]
"""

import argparse
import csv
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tokcount.bpe import BPE  # noqa: E402
from tokcount.spectrum import productive_spectrum  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from e1_exhaustive import all_merge_lists  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def log2(m):
    j = m.bit_length() - 1
    if m != 1 << j:
        raise ValueError("modulus %d is not a power of two" % m)
    return j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=5)
    args = ap.parse_args()
    counts = Counter()
    for k in range(1, args.K + 1):
        for merges in all_merge_lists("ab", k):
            spec = productive_spectrum(BPE.from_merges("ab", merges))
            counts[(k, log2(spec.get("a", 1)), log2(spec.get("b", 1)))] += 1
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, "e1f_moduli.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["k", "log2_a", "log2_b", "schedules"])
        for key in sorted(counts):
            w.writerow([*key, counts[key]])
    print("E1f", sum(counts.values()), "schedules,", len(counts), "cells", flush=True)


if __name__ == "__main__":
    main()
