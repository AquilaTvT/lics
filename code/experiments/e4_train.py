"""E4: residue and parity accuracy under different tokenizers.

Two tasks, each trained from scratch under several tokenizers (3 seeds each):

(a) run residues: input 'x' + 'a'*n, five heads predict n mod m for m in
    {2,3,4,6,8}.  Train on n in [1, 96], test in-distribution and on
    n in [97, 384] (length generalisation).  Tokenizers: characters (M=1),
    BPE doubling chain (M=8), greedy {a, aaa} (M=3), greedy {a,...,a^6} (M=6).
(b) global parity: input a random word over {a,b} of length n, predict n mod 2.
    Train n in [1, 96], test n in [97, 384].  Tokenizers: characters, a BPE
    schedule containing all bigrams and their doublings, and greedy longest match
    with all bigrams.  No star-free readout of an ordered BPE schedule recognises
    binary length parity on all words. With greedy bigram matching, the last
    token of a nonempty word is a single letter exactly when its length is odd.

Model: causal transformer, 2 layers, width 64, 4 heads, clipped relative position
bias (|i-j| <= 16), readout from the last position.

Output: data/e4_train.csv
Usage:  python experiments/e4_train.py [--quick]
"""

import argparse
import csv
import math
import os
import random
import sys
import time
from math import gcd

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tokcount import DEFAULT_SEED  # noqa: E402
from tokcount.bpe import BPE  # noqa: E402
from tokcount.maxmatch import MaxMatch  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
RUN_MODULI = [2, 3, 4, 6, 8]


class CharTok:
    def __init__(self, alphabet):
        self.alphabet = alphabet

    def encode(self, w):
        return list(w)


def run_tokenizers():
    return {
        "chars (M=1)": (CharTok("xa"), 1),
        "BPE doubling (M=8)": (BPE.from_merges("xa", [("a", "a"), ("aa", "aa"), ("aaaa", "aaaa")]), 8),
        "greedy {a,aaa} (M=3)": (MaxMatch(["a", "aaa"], "xa"), 3),
        "greedy {a..a^6} (M=6)": (MaxMatch(["a" * k for k in range(1, 7)], "xa"), 6),
    }


def parity_tokenizers():
    bigrams = ["aa", "ab", "ba", "bb"]
    bpe_merges = [("a", "b"), ("b", "a"), ("a", "a"), ("b", "b"),
                  ("ab", "ab"), ("ba", "ba"), ("aa", "aa"), ("bb", "bb")]
    return {
        "chars": (CharTok("ab"), None),
        "BPE all bigrams": (BPE.from_merges("ab", bpe_merges), None),
        "greedy all bigrams": (MaxMatch(bigrams, "ab"), None),
    }


class RelBiasBlock(nn.Module):
    def __init__(self, d, h, clip=16):
        super().__init__()
        self.h, self.d, self.clip = h, d, clip
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.bias = nn.Embedding(clip + 1, h)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, pad_mask):
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        att = q @ k.transpose(-1, -2) / math.sqrt(D // self.h)
        idx = torch.arange(L)
        rel = (idx[:, None] - idx[None, :]).clamp(min=0, max=self.clip)
        att = att + self.bias(rel).permute(2, 0, 1)[None]
        causal = idx[None, :] > idx[:, None]
        att = att.masked_fill(causal[None, None], float("-inf"))
        att = att.masked_fill(pad_mask[:, None, None, :] & ~torch.eye(L, dtype=torch.bool)[None, None], float("-inf"))
        y = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, L, D)
        x = x + self.proj(y)
        return x + self.mlp(self.ln2(x))


class Model(nn.Module):
    def __init__(self, vocab_size, heads_out, d=64, h=4, layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size + 1, d)  # index 0 = padding
        self.blocks = nn.ModuleList([RelBiasBlock(d, h) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.heads = nn.ModuleList([nn.Linear(d, k) for k in heads_out])

    def forward(self, ids, lengths):
        # right padding: with causal masking no real position ever attends to padding,
        # and we read the hidden state at the last real position of each row
        pad_mask = ids == 0
        x = self.emb(ids)
        for b in self.blocks:
            x = b(x, pad_mask)
        last = self.ln(x[torch.arange(ids.shape[0]), lengths - 1])
        return [hd(last) for hd in self.heads]


def batchify(seqs, vocab):
    L = max(len(s) for s in seqs)
    ids = torch.zeros(len(seqs), L, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor([vocab[t] for t in s])
    return ids, torch.tensor([len(s) for s in seqs])


class CachedTok:
    def __init__(self, tok):
        self.tok, self.cache = tok, {}

    def encode(self, w):
        r = self.cache.get(w)
        if r is None:
            r = self.cache[w] = self.tok.encode(w)
        return r


def train_eval(tok, make_example, moduli, rng, steps, train_range, test_ranges):
    tok = CachedTok(tok)
    # vocabulary: all tokens produced on a large sample
    sample = [tok.encode(make_example(rng, n)[0]) for n in range(1, 400)]
    vocab = {t: i + 1 for i, t in enumerate(sorted({t for s in sample for t in s}))}
    model = Model(len(vocab), moduli)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    for step in range(steps):
        batch = [make_example(rng, rng.randint(*train_range)) for _ in range(64)]
        ids, lens = batchify([tok.encode(w) for w, _ in batch], vocab)
        outs = model(ids, lens)
        loss = sum(F.cross_entropy(o, torch.tensor([lab[i] for _, lab in batch]))
                   for i, o in enumerate(outs))
        opt.zero_grad()
        loss.backward()
        opt.step()
    res = {}
    model.eval()
    with torch.no_grad():
        for name, (lo, hi) in test_ranges.items():
            correct = [0] * len(moduli)
            total = 0
            for _ in range(8):
                batch = [make_example(rng, rng.randint(lo, hi)) for _ in range(64)]
                ids, lens = batchify([tok.encode(w) for w, _ in batch], vocab)
                outs = model(ids, lens)
                for i, o in enumerate(outs):
                    correct[i] += int((o.argmax(-1) == torch.tensor([lab[i] for _, lab in batch])).sum())
                total += len(batch)
            res[name] = [c / total for c in correct]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()
    torch.set_num_threads(2)
    steps = 400 if args.quick else 2000
    seeds = [args.seed] if args.quick else [args.seed, args.seed + 1, args.seed + 2]
    os.makedirs(DATA, exist_ok=True)
    rows = []

    def run_example(rng, n):
        return "x" + "a" * n, [n % m for m in RUN_MODULI]

    def parity_example(rng, n):
        return "".join(rng.choice("ab") for _ in range(n)), [n % 2]

    for name, (tok, M) in run_tokenizers().items():
        for sd in seeds:
            torch.manual_seed(sd)
            rng = random.Random(sd)
            t0 = time.time()
            res = train_eval(tok, run_example, RUN_MODULI, rng, steps, (1, 96),
                             {"id": (1, 96), "ood": (97, 384)})
            for i, m in enumerate(RUN_MODULI):
                rows.append(["run-residue", name, sd, m, res["id"][i], res["ood"][i], gcd(m, M) / m])
            print("run %-24s seed %d  ood %s  (%.0fs)" % (name, sd, [round(a, 2) for a in res["ood"]], time.time() - t0), flush=True)
    for name, (tok, _) in parity_tokenizers().items():
        for sd in seeds:
            torch.manual_seed(sd)
            rng = random.Random(sd)
            t0 = time.time()
            res = train_eval(tok, parity_example, [2], rng, steps, (1, 96), {"id": (1, 96), "ood": (97, 384)})
            pred = 1.0 if name.startswith("greedy") else 0.5
            rows.append(["length-parity", name, sd, 2, res["id"][0], res["ood"][0], pred])
            print("parity %-22s seed %d  id %.2f ood %.2f (%.0fs)" % (name, sd, res["id"][0], res["ood"][0], time.time() - t0), flush=True)
    with open(os.path.join(DATA, "e4_train%s.csv" % ("_quick" if args.quick else "")), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "tokenizer", "seed", "m", "acc_id", "acc_ood", "predicted_ood"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
