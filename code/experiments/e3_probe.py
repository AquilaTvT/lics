"""E3: what a pretrained language model knows about the length of a run.

Inputs are  <random sentence> + " x" + rho * n  with three prefixes per n in [N0, N0 + NV).
We read the hidden state of the last token in every layer and fit a linear
probe for n mod m (m in MODULI).  Train and test use disjoint values of n
(70/30 split of the n-values), so the probe is evaluated on previously unseen lengths.

Prediction: if the model knows exactly what its tokenizer exposes,
i.e. n mod M where M is the measured modulus of the tokenizer for this template,
the reference accuracy is gcd(m, M) / m under uniform residues modulo lcm(m,M).

Outputs: data/e3_probe.csv (model, pattern, layer, m, acc, acc_tokens_only, predicted, M)
         data/e3_moduli.csv (model, pattern, M)
Usage:   python experiments/e3_probe.py [--quick]
"""

import argparse
import csv
import os
import random
import sys
import time
from collections import defaultdict
from itertools import product
from math import gcd
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tokcount import DEFAULT_SEED  # noqa: E402
from tokcount.production import core_signature  # noqa: E402

MODELS = {"gpt2": "openai-community/gpt2", "pythia-160m": "EleutherAI/pythia-160m"}
PATTERNS = [" ", "a", "!", "0", "-"]
MODULI = [2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 24, 32]
N0, NV, PREFIXES = 64, 384, 3
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
SCORE_COLUMNS = ["model", "pattern", "layer", "m", "acc", "acc_tokens_only", "predicted", "M"]

WORDS = ("the river carried old maps past the quiet harbour while seven clerks argued about "
         "a missing ledger and the lamp above the door flickered twice before the bell rang "
         "across fields of barley where nobody had walked since spring").split()


def sentences(rng, k):
    out = []
    for _ in range(k):
        L = rng.randint(4, 24)
        out.append(" ".join(rng.choice(WORDS) for _ in range(L)).capitalize() + ".")
    return out


def measured_template_modulus(tok, rho, prefix):
    sigs = []
    for n in range(1300, 1900):
        ids = tok(prefix + " x" + rho * n)["input_ids"]
        sigs.append(core_signature(ids))
    for p in range(1, 300):
        if all(sigs[i] == sigs[i + p] for i in range(len(sigs) - p)):
            return p
    return None


def last_states(model, tok, texts):
    feats, lasttoks = [], []
    with torch.inference_mode():
        for t in texts:
            ids = tok(t, return_tensors="pt")["input_ids"]
            out = model(ids, output_hidden_states=True)
            feats.append(torch.stack([h[0, -1] for h in out.hidden_states]).numpy())
            lasttoks.append(ids[0, -8:].tolist())
    return np.stack(feats), lasttoks


def probe(Xtr, ytr, Xte, yte):
    """Linear probe: standardised features, one-vs-rest ridge classifier with the
    penalty chosen by efficient leave-one-out cross-validation on the training set."""
    sc = StandardScaler().fit(Xtr)
    clf = RidgeClassifierCV(alphas=(1.0, 10.0, 100.0, 1000.0, 10000.0))
    clf.fit(sc.transform(Xtr), ytr)
    return float((clf.predict(sc.transform(Xte)) == yte).mean())


def token_features(lasttoks, vocab_index):
    X = np.zeros((len(lasttoks), 8 * len(vocab_index)), dtype=np.float32)
    for i, toks in enumerate(lasttoks):
        toks = [None] * (8 - len(toks)) + toks
        for j, t in enumerate(toks):
            if t is not None:
                X[i, j * len(vocab_index) + vocab_index[t]] = 1.0
    return X


def completed_pairs(path, patterns):
    """An interrupted older run can leave only part of the last group on disk."""
    groups = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            groups[row["model"], row["pattern"]].append(row)
    grid = set(product(range(13), MODULI))
    rows, mrows = [], []
    for model, pattern in product(MODELS, map(repr, patterns)):
        group = groups[model, pattern]
        if len(group) != len(grid):
            continue
        try:
            cells = {(int(r["layer"]), int(r["m"])) for r in group}
            periods = {int(r["M"]) for r in group}
            scores = [float(r[k]) for r in group for k in ("acc", "acc_tokens_only", "predicted")]
        except (TypeError, ValueError):
            continue
        if cells == grid and len(periods) == 1 and min(periods) > 0 and all(0 <= x <= 1 for x in scores):
            rows.extend([[r[k] for k in SCORE_COLUMNS] for r in group])
            mrows.append([model, pattern, periods.pop()])
    return rows, mrows


def save_csv(path, columns, rows):
    with NamedTemporaryFile("w", newline="", dir=os.path.dirname(path), delete=False) as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)
    os.replace(f.name, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--resume", action="store_true", help="keep finished (model, pattern) pairs of data/e3_probe.csv")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("E3_THREADS", "2")))
    rng = random.Random(args.seed)
    nv = 96 if args.quick else NV
    patterns = PATTERNS[:2] if args.quick else PATTERNS
    os.makedirs(DATA, exist_ok=True)
    suffix = "_quick" if args.quick else ""
    out_probe = os.path.join(DATA, "e3_probe%s.csv" % suffix)
    out_moduli = os.path.join(DATA, "e3_moduli%s.csv" % suffix)
    rows, mrows = [], []
    if args.resume and os.path.exists(out_probe):
        rows, mrows = completed_pairs(out_probe, patterns)
    done = {(mname, pat) for mname, pat, _ in mrows}
    for mname, repo in MODELS.items():
        model = None
        for rho in patterns:
            # the random stream is advanced exactly as in an uninterrupted run
            ns = list(range(N0, N0 + nv))
            if (mname, repr(rho)) in done:
                sentences(rng, len(ns) * PREFIXES)
                continue
            if model is None:
                from transformers import AutoModelForCausalLM, AutoTokenizer
                tok = AutoTokenizer.from_pretrained(repo)
                model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()
            t0 = time.time()
            M = measured_template_modulus(tok, rho, "The bell rang.")
            mrows.append([mname, repr(rho), M])
            sents = sentences(rng, len(ns) * PREFIXES)
            texts, labels = [], []
            for i, n in enumerate(ns):
                for j in range(PREFIXES):
                    texts.append(sents[i * PREFIXES + j] + " x" + rho * n)
                    labels.append(n)
            labels = np.array(labels)
            X, lasttoks = last_states(model, tok, texts)
            cut = ns[int(0.7 * len(ns))]
            test_ns = {n for n in ns if n >= cut}
            te = np.array([n in test_ns for n in labels])
            vocab_index = {t: k for k, t in enumerate(sorted({t for ts in lasttoks for t in ts}))}
            T = token_features(lasttoks, vocab_index)
            for m in MODULI:
                y = labels % m
                base = probe(T[~te], y[~te], T[te], y[te])
                pred = gcd(m, M) / m if M else float("nan")
                for layer in range(X.shape[1]):
                    acc = probe(X[~te, layer], y[~te], X[te, layer], y[te])
                    rows.append([mname, repr(rho), layer, m, acc, base, pred, M])
            print("%s %r M=%s done in %.0fs" % (mname, rho, M, time.time() - t0), flush=True)
            save_csv(out_probe, SCORE_COLUMNS, rows)
    save_csv(out_moduli, ["model", "pattern", "M"], mrows)


if __name__ == "__main__":
    main()
