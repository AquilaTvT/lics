"""E1: machine checks of the structure theorems on small tokenizers.

E1a  every pair-rank merge list over {a,b} with at most K merges (K=5: 308,816 lists):
     the minimal transducer's maximal subgroups are cyclic 2-groups, the monoid is
     aperiodic iff the spectrum is empty, and the group orders and their
     multiplicities agree with the spectrum (including the largest order).
E1b  random pair-rank and token-rank schedules over 2-3 letters with up to 10 steps.
E1c  period locality (stability lemma, structure theorem (a)): for random schedules and random
     x, sigma, z, compare the period of compressed signatures of x sigma^n z
     on a finite window with M / gcd(M, k), taking M=1 for an inactive root.
E1d  greedy longest match: every vocabulary over {a,b} with tokens of length 2..3,
     plus 6000 random vocabularies (2-3 letters, up to 14 tokens of length <= 6).
     The A5 vocabulary of the universality theorem is verified separately.

Outputs: data/e1_summary.json, data/e1a_by_k.csv, data/e1d_groups.csv
Usage:   python experiments/e1_exhaustive.py [--K 5] [--quick]
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import Counter
from math import gcd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tokcount import DEFAULT_SEED  # noqa: E402
from tokcount.bpe import BPE, BPEStream  # noqa: E402
from tokcount.maxmatch import MaxMatch, block_action, permutation_vocabulary  # noqa: E402
from tokcount.monoid import generate, is_aperiodic, maximal_subgroups  # noqa: E402
from tokcount.production import core_signature  # noqa: E402
from tokcount.spectrum import bpe_spectrum, predicted_run_modulus, productive_spectrum  # noqa: E402
from tokcount.transducer import minimal  # noqa: E402
from tokcount.words import canonical_pattern, primitive_root  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def all_merge_lists(alphabet, k):
    def rec(V, M):
        if len(M) == k:
            yield list(M)
            return
        for u in V:
            for v in V:
                if (u, v) in M or u + v in V:
                    continue
                M.append((u, v))
                V.append(u + v)
                yield from rec(V, M)
                M.pop()
                V.pop()
    yield from rec(list(alphabet), [])


def analyse(bpe):
    m = minimal(BPEStream(bpe))
    M = generate(m.trans, m.n, limit=400000)
    groups = [g for g in maximal_subgroups(M) if g.order > 1]
    spec = bpe_spectrum(bpe)
    if productive_spectrum(bpe) != spec:
        raise AssertionError("target parsing and periodic necklaces give different spectra")
    return m.n, len(M), groups, spec, is_aperiodic(M)


def check(groups, spec, aperiodic):
    ok_cyclic2 = all(g.cyclic and (g.order & (g.order - 1)) == 0 for g in groups)
    ok_aper = aperiodic == (len(spec) == 0)
    max_g = max([g.order for g in groups], default=1)
    ok_max = max_g == max(spec.values(), default=1)
    expected = Counter()
    for root, modulus in spec.items():
        expected[modulus] += len(root)
    return ok_cyclic2, ok_aper, ok_max, max_g, Counter(g.order for g in groups) == expected


def e1a(K):
    rows, tot = [], Counter()
    hist = Counter()
    for k in range(1, K + 1):
        c = Counter()
        t0 = time.time()
        for merges in all_merge_lists("ab", k):
            n, size, groups, spec, aper = analyse(BPE.from_merges("ab", merges))
            a, b, d, max_g, multiplicities = check(groups, spec, aper)
            c["lists"] += 1
            c["aperiodic"] += aper
            c["ok_cyclic2"] += a
            c["ok_aperiodicity"] += b
            c["ok_maxorder"] += d
            c["ok_multiplicities"] += multiplicities
            c["max_states"] = max(c["max_states"], n)
            c["max_monoid"] = max(c["max_monoid"], size)
            for g in groups:
                hist[g.name] += 1
            hist_key = "maxorder_%d" % max_g
            c[hist_key] += 1
        rows.append(dict(k=k, seconds=round(time.time() - t0, 1), **c))
        tot.update({key: val for key, val in c.items() if not key.startswith("max_")})
        print("E1a k=%d lists=%d (%.0fs)" % (k, c["lists"], time.time() - t0), flush=True)
    return rows, dict(tot), dict(hist)


def random_schedule(rng, alphabet, k, p_self=0.35, max_len=12):
    V, M = list(alphabet), []
    for _ in range(5000):
        if len(M) == k:
            break
        u = rng.choice(V)
        v = u if rng.random() < p_self else rng.choice(V)
        if (u, v) in M or u + v in V or len(u + v) > max_len:
            continue
        M.append((u, v))
        V.append(u + v)
    return M


def e1b(n_lists, rng):
    c, hist = Counter(), Counter()
    for t in range(n_lists):
        alphabet = "ab" if t % 2 == 0 else "abc"
        merges = random_schedule(rng, alphabet, rng.randint(3, 10))
        if t % 4 == 3:
            bpe = BPE.from_token_ranks(alphabet, [u + v for (u, v) in merges])
            kind = "token_rank"
        else:
            bpe = BPE.from_merges(alphabet, merges)
            kind = "pair_rank"
        try:
            n, size, groups, spec, aper = analyse(bpe)
        except RuntimeError:
            c["skipped_large"] += 1
            continue
        a, b, d, _, multiplicities = check(groups, spec, aper)
        c[kind] += 1
        c["ok_cyclic2"] += a
        c["ok_aperiodicity"] += b
        c["ok_maxorder"] += d
        c["ok_multiplicities"] += multiplicities
        for g in groups:
            hist[g.name] += 1
    return dict(c), dict(hist)


def measured_period(bpe, x, sigma, z, n0=48, span=160):
    sigs = [core_signature(bpe.encode(x + sigma * n + z), max_period=24) for n in range(n0, n0 + span)]
    for p in range(1, span // 2):
        if all(sigs[i] == sigs[i + p] for i in range(len(sigs) - p)):
            return p
    return None


def e1c(n_cases, rng):
    c = Counter()
    examples = []
    for t in range(n_cases):
        alphabet = "ab" if t % 2 == 0 else "abc"
        merges = random_schedule(rng, alphabet, rng.randint(3, 9), p_self=0.45, max_len=8)
        bpe = BPE.from_merges(alphabet, merges)
        spec = bpe_spectrum(bpe)
        # choose sigma: half the time a power of a live pattern, otherwise random
        if spec and rng.random() < 0.5:
            rho = rng.choice(sorted(spec))
            r = rng.randrange(len(rho))
            sigma = (rho[r:] + rho[:r]) * rng.randint(1, 3)
        else:
            sigma = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 7)))
        x = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 4)))
        z = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 4)))
        pred = predicted_run_modulus(spec, sigma)
        meas = measured_period(bpe, x, sigma, z)
        c["cases"] += 1
        c["agree"] += int(meas == pred)
        c["nontrivial_pred"] += int(pred > 1)
        if len(primitive_root(sigma)) > bpe.max_token_length:
            c["long_root_cases"] += 1
            c["long_root_period1"] += int(meas == 1)
        if meas != pred and len(examples) < 10:
            examples.append(dict(merges=merges, x=x, sigma=sigma, z=z, pred=pred, meas=meas))
    return dict(c), examples


def e1d(rng, n_samples):
    import itertools
    out_rows = []
    cands = ["".join(p) for L in (2, 3) for p in itertools.product("ab", repeat=L)]
    hist = Counter()
    for mask in range(1 << len(cands)):
        V = [cc for i, cc in enumerate(cands) if mask >> i & 1]
        m = minimal(MaxMatch(V, "ab"))
        M = generate(m.trans, m.n)
        names = sorted({g.name for g in maximal_subgroups(M) if g.order > 1})
        for nm in names:
            hist[nm] += 1
        hist["vocabularies"] += 1
    out_rows.append(dict(search="exhaustive_len2-3_ab", **hist))
    # random search for larger groups
    hist2, witness = Counter(), {}
    tried = 0
    for _ in range(n_samples):
        a = rng.choice(["ab", "abc"])
        V = sorted({"".join(rng.choice(a) for _ in range(rng.randint(2, 6))) for _ in range(rng.randint(3, 14))})
        try:
            m = minimal(MaxMatch(V, a))
            if m.n > 40:
                hist2["skipped_large"] += 1
                continue
            M = generate(m.trans, m.n, limit=150000)
        except RuntimeError:
            hist2["skipped_large"] += 1
            continue
        tried += 1
        for g in {g.name for g in maximal_subgroups(M) if g.order > 1}:
            hist2[g] += 1
            witness.setdefault(g, (a, V))
    hist2["vocabularies"] = tried
    out_rows.append(dict(search="random", **hist2))
    return out_rows, {k: v for k, v in witness.items()}


def a5_witness():
    gens = {"x": (2, 3, 1, 4, 5), "y": (2, 3, 4, 5, 1)}
    vocab, alphabet = permutation_vocabulary(5, gens, "pqrsu")
    mm = MaxMatch(vocab, alphabet)
    perms = {}
    for g in gens:
        perms[g] = tuple(len(block_action(mm, "pqrsu"[5 - j:], g + "pqrsu")[0]) for j in range(1, 6))
    # closure of the induced permutations
    group = {tuple(range(1, 6))}
    frontier = list(group)
    while frontier:
        p = frontier.pop()
        for q in perms.values():
            r = tuple(q[p[i] - 1] for i in range(5))
            if r not in group:
                group.add(r)
                frontier.append(r)
    return dict(vocabulary_size=len(set(vocab) | set(alphabet)), alphabet_size=len(alphabet),
                induced=perms, group_order=len(group))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    os.makedirs(DATA, exist_ok=True)
    K = 3 if args.quick else args.K
    rows, tot, hist = e1a(K)
    sfx = "_quick" if args.quick else ""
    with open(os.path.join(DATA, "e1a_by_k%s.csv" % sfx), "w", newline="") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda s: (s != "k", s))
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    b, bhist = e1b(400 if args.quick else 4000, rng)
    print("E1b", b, flush=True)
    cc, ex = e1c(300 if args.quick else 3000, rng)
    print("E1c", cc, flush=True)
    drows, witness = e1d(rng, 300 if args.quick else 6000)
    print("E1d", drows, flush=True)
    with open(os.path.join(DATA, "e1d_groups%s.csv" % sfx), "w", newline="") as f:
        keys = sorted({k for r in drows for k in r})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in drows:
            w.writerow(r)
    a5 = a5_witness()
    print("A5", a5, flush=True)
    summary = dict(seed=args.seed, K=K, e1a_total=tot, e1a_group_names=hist, e1b=b, e1b_group_names=bhist,
                   e1c=cc, e1c_disagreements=ex, e1d_witnesses={k: v for k, v in witness.items()}, a5=a5)
    with open(os.path.join(DATA, "e1_summary%s.json" % sfx), "w") as f:
        json.dump(summary, f, indent=1, default=str)


if __name__ == "__main__":
    main()
