"""E2: run-length moduli of fifteen production tokenizers, measured vs. predicted.

For every tokenizer and pattern rho we
  (1) measure the modulus by tokenizing 'x' + rho*n + 'x' (n = 1300..1999), and
  (2) predict it from the static description of the tokenizer (merge list,
      pre-tokenizer, added tokens, vocabulary scores) without encoding the probe
      strings, as described in the section 'Fifteen production tokenizers'.

Output: data/e2_production.csv  (one row per tokenizer x pattern)
Usage:  python experiments/e2_production.py [--quick]
"""

import argparse
import csv
import os
import sys
import time
from math import gcd

import regex

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tokcount.production import (TIKTOKEN, gpt2_byte_map, hf_bpe_schedule, load_hf,  # noqa: E402
                                 measured_modulus, tiktoken_schedule)
from tokcount.spectrum import steady_state  # noqa: E402
from tokcount.words import canonical_pattern, primitive_root  # noqa: E402

PATTERNS = [chr(c) for c in range(33, 127)] + [" ", "\n", "\t"] + \
    ["ab", "ha", "xo", "01", "10", "..", "-=", "lo", "ab ", "na"]
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "e2_production.csv")
# Measurement window (n0, span).  The default lies far beyond every token length.
# The Hugging Face WordPiece implementation is quadratic in the word length, so for
# BERT (longest token 18 characters) we use a shorter window that is still more than
# ten times longer than any token.
WINDOW = {"bert": (200, 300)}


# ----------------------------------------------------------- chunk geometry
def chunk_geometry(spans, rho, n):
    """spans: list of (start, end) in 'x'+rho*n+'x'.  Returns ('deleted'|'unbounded'|'bounded', period)."""
    L = len(rho)
    lo, hi = 1 + n * L // 4, 1 + 3 * n * L // 4
    covering = [(s, e) for (s, e) in spans if s < hi and e > lo]
    if not covering:
        return "deleted", 1
    if any(e - s > n * L // 3 for (s, e) in covering):
        return "unbounded", 1
    bounds = sorted({s for (s, e) in spans if lo <= s < hi})
    inner = [b for b in bounds if lo + 100 * L <= b < hi - 100 * L]
    bset = set(bounds)
    for per in range(1, 60):
        if all((b + per * L) in bset for b in inner):
            return "bounded", per
    return "bounded", 0


def middle_root(chunk_text):
    m = len(chunk_text)
    seg = chunk_text[m // 3: 2 * m // 3]
    for d in range(1, 64):
        if all(seg[i] == seg[i + d] for i in range(len(seg) - d)):
            return seg[:d]
    return None


def bpe_prediction(bpe, cache, mapped_rho_root, k):
    lyn, _ = canonical_pattern(mapped_rho_root)
    if lyn not in cache:
        _, e, live = steady_state(bpe, lyn)
        cache[lyn] = e if live else 1
    M = cache[lyn]
    return M // gcd(M, k), M


def nonmonotone_for(merges_ranked, root):
    """True if some merge whose result is a power of `root` uses an operand that is
    created only by a later merge (the hypothesis of the pass/priority-queue
    equivalence fails for this pattern)."""
    def is_power(t):
        return len(t) % len(root) == 0 and t == root * (len(t) // len(root))
    created = {}
    for i, (u, v) in enumerate(merges_ranked):
        if is_power(u + v):
            created.setdefault(u + v, i)
    for i, (u, v) in enumerate(merges_ranked):
        if not is_power(u + v):
            continue
        for x in (u, v):
            if len(x) > 1 and created.get(x, -1) > i:
                return True
    return False


def greedy_period(vocab, run_text):
    """Steady-state token period (in characters) of greedy longest match on run_text."""
    maxlen = max(len(t) for t in vocab)
    out, i = [], 0
    while i < len(run_text):
        for k in range(min(maxlen, len(run_text) - i), 0, -1):
            if run_text[i:i + k] in vocab or k == 1:
                out.append(run_text[i:i + k])
                i += k
                break
    mid = out[len(out) // 4: 3 * len(out) // 4]
    for d in range(1, len(mid)):
        if all(mid[j] == mid[j + d] for j in range(len(mid) - d)):
            return len("".join(mid[:d]))
    return 0


def unigram_cycle_period(scores, root):
    """Minimum cost-per-character cycle of the segmentation graph of root^Z (Unigram proposition)."""
    r = len(root)
    big = root * 64
    edges = []
    for i in range(r):
        for ln in range(1, 40 * r + 1):
            s = big[i:i + ln]
            if s in scores:
                edges.append((i, (i + ln) % r, -scores[s], ln))
    best = None

    def dfs(start, node, cost, length, visited, path_len):
        nonlocal best
        for (a, b, c, ln) in edges:
            if a != node:
                continue
            if b == start:
                tot_c, tot_l = cost + c, length + ln
                ratio = tot_c / tot_l
                if best is None or ratio < best[0] - 1e-12:
                    best = (ratio, tot_l)
            elif b not in visited and b > start:
                dfs(start, b, cost + c, length + ln, visited | {b}, path_len + 1)

    for s0 in range(r):
        dfs(s0, s0, 0.0, 0, {s0}, 0)
    if best is None:
        return 0
    return best[1] // r


# ------------------------------------------------------------- tokenizers
def run_tiktoken(name, patterns, writer, quick):
    bpe, encode, enc = tiktoken_schedule(name)
    pat = regex.compile(enc._pat_str)
    cache = {}
    for rho in patterns:
        n = 600
        text = "x" + rho * n + "x"
        spans = [m.span() for m in pat.finditer(text)]
        kind, per = chunk_geometry(spans, rho, n)
        if kind == "unbounded":
            big = max(spans, key=lambda s: s[1] - s[0])
            chunk = text[big[0]:big[1]].encode("utf-8").decode("latin-1")
            root = middle_root(chunk)
            k = len(rho.encode("utf-8")) // len(root) if root else 1
            pred, M = bpe_prediction(bpe, cache, root, k)
            source = "bpe-spectrum"
        elif kind == "bounded":
            pred, source = per, "regex-chunker"
        else:
            pred, source = 1, "removed"
        meas = measured_modulus(encode, rho, span=400 if quick else 700)
        writer.writerow([name, "BPE/token-rank", repr(rho), meas, pred, source, int(meas == pred)])


def run_hf(name, patterns, writer, quick):
    h = load_hf(name)
    t = h.tok
    mtype = h.model_type
    added = [a["content"] for a in h.cfg.get("added_tokens", []) if not a.get("special", False)]
    bpe, cache = (hf_bpe_schedule(h), {}) if mtype == "BPE" else (None, {})
    merge_pairs = [next(iter(st.pairs)) for st in bpe.steps] if bpe else []  # pair rank: one pair per step
    vocab = h.cfg["model"]["vocab"]
    if mtype == "Unigram":
        scores = {p: s for p, s in vocab}
    for rho in patterns:
        n = 600
        text = "x" + rho * n + "x"
        # added-token layer (greedy longest match on the raw text)
        powers = [a for a in added if len(a) >= 2 * len(rho) and len(a) % len(rho) == 0
                  and a == rho * (len(a) // len(rho))]
        if powers:
            per = greedy_period(set(added) | set(rho), rho * 300) // len(rho)
            pred, source = per, "added-tokens"
        else:
            norm = t.normalizer.normalize_str(text) if t.normalizer is not None else text
            if t.pre_tokenizer is not None:
                pieces = t.pre_tokenizer.pre_tokenize_str(norm)
            else:
                pieces = [(norm, (0, len(norm)))]
            spans = [off for (_, off) in pieces]
            # offsets refer to the normalized string; when normalization changes the
            # length (Prepend of the meta-space), shift so that the run starts at 1
            shift = len(norm) - len(text)
            spans = [(s - shift, e - shift) for (s, e) in spans]
            kind, per = chunk_geometry(spans, rho, n)
            if kind == "unbounded":
                big = max(pieces, key=lambda p: len(p[0]))[0]
                root = middle_root(big)
                k = len(rho) // len(root) if root and len(rho) % len(root) == 0 else 1
                if mtype == "BPE" and nonmonotone_for(merge_pairs, root):
                    powers_v = {t for t in vocab if len(t) % len(root) == 0 and t == root * (len(t) // len(root))}
                    M = greedy_period(powers_v | {root}, root * 400) // len(root)
                    pred, source = (M // gcd(M, k) if M else 1), "bpe-nonmonotone-greedy"
                elif mtype == "BPE":
                    pred, M = bpe_prediction(bpe, cache, root, k)
                    source = "bpe-spectrum"
                elif mtype == "WordPiece":
                    cont = {w[2:] for w in vocab if w.startswith("##")}
                    M = greedy_period(cont, root * 400) // len(root)
                    pred, source = (M // gcd(M, k) if M else 1), "wordpiece-greedy"
                else:
                    M = unigram_cycle_period(scores, root)
                    pred, source = (M // gcd(M, k) if M else 1), "unigram-rate"
            elif kind == "bounded":
                pred, source = per, "pretokenizer-chunker"
            else:
                pred, source = 1, "removed"
        n0, span = WINDOW.get(name, (1300, 700))
        meas = measured_modulus(h.encode, rho, n0=n0, span=min(span, 400) if quick else span)
        writer.writerow([name, mtype, repr(rho), meas, pred, source, int(meas == pred)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    subset = ap.add_mutually_exclusive_group()
    subset.add_argument("--only", default=None)
    subset.add_argument("--update", default=None, help="recompute these tokenizers and replace their rows in the main CSV")
    args = ap.parse_args()
    if args.quick and args.update:
        ap.error("--update requires the full measurement window and pattern set; use --quick --only for a separate CSV")
    patterns = PATTERNS[:20] if args.quick else PATTERNS
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    names = TIKTOKEN + ["gpt2", "pythia", "phi2", "qwen2.5", "olmo2", "smollm2", "mistral", "llama2",
                        "bert", "t5", "xlmr"]
    if args.update:
        import io
        requested = args.update.split(",")
        if len(set(requested)) != len(requested) or any(name not in names for name in requested):
            ap.error("--update expects distinct tokenizer names from the production set")
        with open(OUT, newline="") as f:
            keep = [r for r in csv.reader(f) if r and r[0] not in requested]
        buf = io.StringIO()
        w = csv.writer(buf)
        for name in requested:
            if name in TIKTOKEN:
                run_tiktoken(name, patterns, w, args.quick)
            else:
                run_hf(name, patterns, w, args.quick)
        new = list(csv.reader(io.StringIO(buf.getvalue())))
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile("w", newline="", dir=os.path.dirname(OUT), delete=False) as f:
            ww = csv.writer(f)
            ww.writerow(keep[0])
            rows = keep[1:] + new
            rows.sort(key=lambda r: names.index(r[0]))
            ww.writerows(rows)
        os.replace(f.name, OUT)
        print("updated", args.update)
        return
    if args.only:
        names = args.only.split(",")
    out = OUT if not args.only else OUT.replace(".csv", "_%s.csv" % args.only.replace(",", "_"))
    if args.quick:
        out = out.replace(".csv", "_quick.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tokenizer", "algorithm", "pattern", "measured", "predicted", "source", "agree"])
        for name in names:
            t0 = time.time()
            if name in TIKTOKEN:
                run_tiktoken(name, patterns, w, args.quick)
            else:
                run_hf(name, patterns, w, args.quick)
            f.flush()
            print("%-12s done in %.0fs" % (name, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
