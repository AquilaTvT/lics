"""E1e: which regular languages a schedule makes first-order definable.

The paper's theorem on the spectrum a language needs says, for a merge schedule S
and a regular language L, that
  (ii)  m_L(rho) divides M_S(rho) for every primitive necklace rho, and
  (iii) the token language tau_S(L) is star-free
are equivalent (and equivalent to L lying in the star-free shadow of S).  This
script computes both sides independently on random instances:

* (ii) from the syntactic monoid of L (tokcount.language.needed_spectrum) and
  the spectrum of S (Algorithm 1);
* (iii) from the minimal transducer of tau_S: the image of Sigma^* is
  determinised, intersected with pi^{-1}(L), minimised, and its transition monoid
  is tested for aperiodicity.

It also checks, for every schedule used, that the image of tau_S is the local
language of canonical tokens and canonical adjacent pairs.

Part A uses languages L = tau_T^{-1}(K) for random schedules T and random star-free
token tests K, and compares (ii) and (iii) for T itself, for the realisation of
m_L (Theorem realisation), and for realisations with one modulus halved or one
extra doubling.  Part B uses random automata with two to five states.

Outputs: data/e1e_languages.json, data/e1e_languages.csv
Usage:   python experiments/e1e_languages.py [--seed 637] [--quick]
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tokcount import DEFAULT_SEED  # noqa: E402
from tokcount.bpe import BPE, BPEStream  # noqa: E402
from tokcount.language import (canonical_by_bigrams, DFA, divides_spectrum, equivalent,  # noqa: E402
                               image_automaton, image_is_star_free, minimize, needed_spectrum,
                               preimage, restrict, syntactic_monoid)
from tokcount.spectrum import productive_spectrum, synthesize_spectrum  # noqa: E402
from tokcount.transducer import minimal  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
ALPHABET = ("a", "b")


def random_schedule(rng, steps):
    vocab, merges = list(ALPHABET), []
    for _ in range(steps):
        for _ in range(100):
            u = rng.choice(vocab)
            v = u if rng.random() < 0.4 else rng.choice(vocab)
            if u + v not in vocab:
                merges.append((u, v))
                vocab.append(u + v)
                break
    return BPE.from_merges(ALPHABET, merges)


# ------------------------------------------------------------- token tests
def _complete(alphabet, table, start, accept):
    n = len(next(iter(table.values())))
    return DFA(tuple(alphabet), {t: tuple(table[t]) for t in alphabet}, start, frozenset(accept), n)


def last_is(vocab, x):
    return _complete(vocab, {t: (1 if t == x else 0,) * 2 for t in vocab}, 0, {1})


def first_is(vocab, x):
    # 0 start, 1 first token was x, 2 first token was something else
    return _complete(vocab, {t: ((1 if t == x else 2), 1, 2) for t in vocab}, 0, {1})


def has_pair(vocab, x, y):
    # 0 nothing, 1 last token x, 2 found x y
    table = {}
    for t in vocab:
        table[t] = (1 if t == x else 0,
                    2 if t == y else (1 if t == x else 0),
                    2)
    return _complete(vocab, table, 0, {2})


def twice(vocab, x):
    return _complete(vocab, {t: ((1, 2, 2) if t == x else (0, 1, 2)) for t in vocab}, 0, {2})


def combine(d1, d2, op):
    states = [(p, q) for p in range(d1.n) for q in range(d2.n)]
    index = {s: i for i, s in enumerate(states)}
    delta = {t: tuple(index[(d1.delta[t][p], d2.delta[t][q])] for (p, q) in states) for t in d1.alphabet}
    accept = {index[(p, q)] for (p, q) in states if op(p in d1.accept, q in d2.accept)}
    return DFA(d1.alphabet, delta, index[(d1.start, d2.start)], frozenset(accept), len(states))


def random_token_test(rng, vocab):
    def atom():
        kind = rng.choice(["last", "first", "pair", "twice"])
        if kind == "last":
            return last_is(vocab, rng.choice(vocab))
        if kind == "first":
            return first_is(vocab, rng.choice(vocab))
        if kind == "pair":
            return has_pair(vocab, rng.choice(vocab), rng.choice(vocab))
        return twice(vocab, rng.choice(vocab))
    d = atom()
    if rng.random() < 0.5:
        op = rng.choice([lambda x, y: x and y, lambda x, y: x or y, lambda x, y: x != y,
                         lambda x, y: x and not y])
        d = combine(d, atom(), op)
    return d


def random_dfa(rng):
    n = rng.randint(2, 5)
    delta = {a: tuple(rng.randrange(n) for _ in range(n)) for a in ALPHABET}
    accept = frozenset(q for q in range(n) if rng.random() < 0.5) or frozenset({0})
    return minimize(DFA(ALPHABET, delta, 0, accept, n))


# ------------------------------------------------------------------ checks
class Checker:
    def __init__(self):
        self.cache = {}
        self.rows = []
        self.adjacency = Counter()

    def schedule_data(self, bpe):
        key = tuple((s.target, tuple(sorted(s.pairs))) for s in bpe.steps)
        if key not in self.cache:
            m = minimal(BPEStream(bpe))
            img, tokens = image_automaton(m, list(bpe.alphabet))
            local = canonical_by_bigrams(bpe)
            same = equivalent(minimize(img), minimize(restrict(local, tokens)))
            self.adjacency[same] += 1
            if not same:
                raise AssertionError("image differs from the bigram-local language")
            self.cache[key] = (m, productive_spectrum(bpe))
        return self.cache[key]

    def compare(self, part, label, bpe, L, needed, expected=None):
        m, spec = self.schedule_data(bpe)
        crit = divides_spectrum(needed, spec)
        img = image_is_star_free(bpe, L, transducer=m)
        self.rows.append({
            "part": part, "case": label, "steps": len(bpe.steps),
            "spectrum": json.dumps(spec, sort_keys=True),
            "needed": "infinite" if needed is None else json.dumps(needed, sort_keys=True),
            "criterion": int(crit), "image_star_free": "skip" if img is None else int(img),
            "agree": "skip" if img is None else int(img == crit),
            "expected": "" if expected is None else int(expected),
        })
        if img is not None and img != crit:
            raise AssertionError(f"criterion {crit} but image star-free {img}: {spec} {needed}")
        if expected is not None and crit != expected:
            raise AssertionError("theory predicts a different criterion value")
        return crit


def halve(needed, rho):
    out = dict(needed)
    out[rho] //= 2
    if out[rho] == 1:
        del out[rho]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    rng = random.Random(args.seed + 5)
    n_a, n_b = (150, 150) if args.quick else (1500, 1500)
    chk = Checker()
    t0 = time.time()
    sizes = []

    # Part A: languages read through a schedule T
    languages_a = 0
    while languages_a < n_a:
        T = random_schedule(rng, rng.randint(1, 5))
        K = random_token_test(rng, T.vocab)
        L = preimage(T, K, transducer=chk.schedule_data(T)[0])
        needed = needed_spectrum(L)
        sizes.append(syntactic_monoid(L).size)
        if needed is None:
            raise AssertionError("a language in the shadow of T needs infinitely many moduli")
        languages_a += 1
        chk.compare("A", "own schedule", T, L, needed, expected=True)
        chk.compare("A", "realisation", synthesize_spectrum(ALPHABET, needed), L, needed, expected=True)
        for rho in sorted(needed):
            chk.compare("A", "one modulus halved", synthesize_spectrum(ALPHABET, halve(needed, rho)),
                        L, needed, expected=False)
        extra = dict(needed)
        rho = rng.choice(["a", "b", "ab", "aab", "abb"])
        extra[rho] = 2 * extra.get(rho, 1)
        chk.compare("A", "one extra doubling", synthesize_spectrum(ALPHABET, extra), L, needed, expected=True)

    # Part B: random automata against random schedules
    for _ in range(n_b):
        L = random_dfa(rng)
        needed = needed_spectrum(L)
        sizes.append(syntactic_monoid(L).size)
        if rng.random() < 0.5:
            S = random_schedule(rng, rng.randint(1, 5))
        else:
            spec = {rho: 2 ** rng.randint(1, 3)
                    for rho in rng.sample(["a", "b", "ab", "aab", "abb"], rng.randint(0, 3))}
            S = synthesize_spectrum(ALPHABET, spec)
        chk.compare("B", "random", S, L, needed)
        if needed is not None and all(m & (m - 1) == 0 for m in needed.values()):
            chk.compare("B", "realisation", synthesize_spectrum(ALPHABET, needed), L, needed, expected=True)

    rows = chk.rows
    compared = [r for r in rows if r["agree"] != "skip"]
    summary = {
        "seed": args.seed, "quick": args.quick,
        "pairs": len(rows), "compared": len(compared),
        "agree": sum(r["agree"] for r in compared),
        "skipped": len(rows) - len(compared),
        "criterion_true": sum(r["criterion"] for r in compared),
        "criterion_false": sum(1 - r["criterion"] for r in compared),
        "languages_part_a": languages_a, "automata_part_b": n_b,
        "random_automata_infinite": sum(1 for r in rows if r["part"] == "B" and r["case"] == "random"
                                        and r["needed"] == "infinite"),
        "schedules_checked_for_bigrams": sum(chk.adjacency.values()),
        "bigram_characterisation_holds": chk.adjacency[True],
        "largest_syntactic_monoid": max(sizes),
        "cases": dict(Counter(f'{r["part"]}: {r["case"]}' for r in rows)),
        "seconds": round(time.time() - t0, 1),
    }
    suffix = "_quick" if args.quick else ""
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, f"e1e_languages{suffix}.json"), "w") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
    with open(os.path.join(DATA, f"e1e_languages{suffix}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summary, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
