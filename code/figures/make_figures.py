"""Build every figure, table and number used in the paper from data/ only.

Outputs
  figures/out/fig_production.pdf   Fig. 2  measured moduli of 15 tokenizers
  figures/out/fig_probe.pdf        Fig. 3  probe accuracy vs. prediction
  figures/out/fig_train.pdf        Fig. 4  controlled training
  figures/out/numbers.tex          \\newcommand macros for every number quoted in the text
  figures/out/tab_production.tex   Table: per-tokenizer summary
  figures/out/tab_e1.tex           Table: machine checks
Usage: python figures/make_figures.py
"""

import csv
import json
import os
from collections import Counter, defaultdict
from math import gcd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "out")
plt.style.use(os.path.join(HERE, "aquila.mplstyle"))

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2 = "#191919", "#666666"

TOKENIZER_ORDER = [
    ("r50k_base", "GPT-2/3 (r50k)", "BPE, token rank"),
    ("p50k_base", "Codex (p50k)", "BPE, token rank"),
    ("cl100k_base", "GPT-4 (cl100k)", "BPE, token rank"),
    ("o200k_base", "GPT-4o (o200k)", "BPE, token rank"),
    ("gpt2", "GPT-2 (HF)", "BPE, pair rank"),
    ("pythia", "Pythia/NeoX", "BPE, pair rank"),
    ("phi2", "Phi-2", "BPE, pair rank"),
    ("qwen2.5", "Qwen2.5", "BPE, pair rank"),
    ("olmo2", "OLMo-2", "BPE, pair rank"),
    ("smollm2", "SmolLM2", "BPE, pair rank"),
    ("mistral", "Mistral", "BPE, pair rank"),
    ("llama2", "Llama-2", "BPE, pair rank"),
    ("bert", "BERT", "WordPiece"),
    ("t5", "T5", "Unigram"),
    ("xlmr", "XLM-R", "Unigram"),
]
GRID_PATTERNS = [" ", "a", "e", "z", "0", "7", "-", "=", ".", "!", "*", "#", "_", "~", "/", "ha", "ab"]


def read_csv(name):
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def is_pow2(n):
    return n >= 1 and n & (n - 1) == 0


def fmt_int(n):
    return "{:,}".format(n).replace(",", "{,}")


# ---------------------------------------------------------------- Fig. 2
def fig_production(rows, macros):
    by = {(r["tokenizer"], r["pattern"]): r for r in rows}
    present = [t for t in TOKENIZER_ORDER if any(k[0] == t[0] for k in by)]
    fig, ax = plt.subplots(figsize=(5.9, 3.4))
    ax.grid(False)
    for i, (tid, label, fam) in enumerate(present):
        for j, p in enumerate(GRID_PATTERNS):
            r = by.get((tid, repr(p)))
            if r is None or not r["measured"]:
                continue
            m = int(r["measured"])
            if m == 1:
                face, txtc = "#f4f4f4", INK2
            elif is_pow2(m):
                # blue, lightness by log2 (sequential, one hue)
                t = min(1.0, (m.bit_length() - 1) / 8)
                base = to_rgb(BLUE)
                face = tuple(1 - (1 - c) * (0.25 + 0.75 * t) for c in base)
                txtc = INK if t < 0.6 else "white"
            else:
                face, txtc = ORANGE, INK
            ax.add_patch(plt.Rectangle((j, i), 0.94, 0.9, facecolor=face, edgecolor="white", linewidth=0))
            mark = "" if r["agree"] == "1" else "*"
            ax.text(j + 0.47, i + 0.45, "%d%s" % (m, mark), ha="center", va="center", fontsize=6.3, color=txtc)
    ax.set_xlim(0, len(GRID_PATTERNS))
    ax.set_ylim(len(present), 0)
    ax.set_xticks([j + 0.47 for j in range(len(GRID_PATTERNS))])
    ax.set_xticklabels(["space" if p == " " else p for p in GRID_PATTERNS], fontfamily="monospace", fontsize=7)
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.45 for i in range(len(present))])
    ax.set_yticklabels(["%s" % lab for (_, lab, _) in present])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    # family brackets on the right
    fams = []
    for i, (_, _, fam) in enumerate(present):
        if not fams or fams[-1][0] != fam:
            fams.append([fam, i, i])
        else:
            fams[-1][2] = i
    for fam, a, b in fams:
        x = len(GRID_PATTERNS) + 0.15
        ax.plot([x, x], [a + 0.08, b + 0.82], color=INK2, lw=0.6, clip_on=False)
        ax.text(x + 0.2, (a + b + 0.9) / 2, fam, va="center", ha="left", fontsize=6.5, color=INK2, clip_on=False)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor="#f4f4f4", label="1 (no counter)"),
               Patch(facecolor=BLUE, label="power of two"),
               Patch(facecolor=ORANGE, label="other modulus")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.02), ncol=3, fontsize=7,
              handlelength=1.2, columnspacing=1.2)
    fig.savefig(os.path.join(OUT, "fig_production.pdf"))
    plt.close(fig)


def table_production(rows, macros):
    groups = defaultdict(list)
    for r in rows:
        groups[r["tokenizer"]].append(r)
    lines = [r"\begin{tabular}{@{}llrrrl@{}}", r"\toprule",
             r"Tokenizer & Algorithm & agree & counters & max & moduli $\ne 2^j$ (source) \\", r"\midrule"]
    total = agree = 0
    nonpow = Counter()
    for tid, label, fam in TOKENIZER_ORDER:
        rs = groups.get(tid)
        if not rs:
            continue
        a = sum(int(r["agree"]) for r in rs)
        meas = [int(r["measured"]) for r in rs if r["measured"]]
        cnt = sum(1 for m in meas if m > 1)
        mx = max(meas) if meas else 0
        odd = sorted({(int(r["measured"]), r["source"]) for r in rs if r["measured"] and not is_pow2(int(r["measured"]))})
        src_short = {"regex-chunker": "regex", "pretokenizer-chunker": "regex", "added-tokens": "added",
                     "unigram-rate": "Unigram", "wordpiece-greedy": "greedy", "bpe-spectrum": "BPE",
                     "bpe-nonmonotone-greedy": "out-of-order merges"}
        oddtxt = ", ".join("%d" % m for m in sorted({m for m, _ in odd}))
        if odd:
            oddtxt += " (%s)" % ", ".join(sorted({src_short.get(s, s) for _, s in odd}))
        for m, s in odd:
            nonpow[s] += 1
        lines.append(r"%s & %s & %d/%d & %d & %d & %s \\" % (label, fam, a, len(rs), cnt, mx, oddtxt or "--"))
        total += len(rs)
        agree += a
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(OUT, "tab_production.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    macros["ProdPairs"] = fmt_int(total)
    macros["ProdAgree"] = fmt_int(agree)
    macros["ProdTokenizers"] = str(len(groups))
    bpe_rows = [r for r in rows if r["source"] == "bpe-spectrum" and r["measured"]]
    macros["ProdBPEPairs"] = fmt_int(len(bpe_rows))
    macros["ProdBPENonPow"] = str(sum(1 for r in bpe_rows if not is_pow2(int(r["measured"]))))
    macros["ProdBPECounters"] = fmt_int(sum(1 for r in bpe_rows if int(r["measured"]) > 1))
    macros["ProdMaxBPE"] = str(max(int(r["measured"]) for r in bpe_rows))
    macros["ProdNonMonoRows"] = str(sum(1 for r in rows if r["source"] == "bpe-nonmonotone-greedy"))


def table_production_full(rows):
    """Supplement table: measured modulus for every pattern (rows) and tokenizer (columns)."""
    by = {(r["tokenizer"], r["pattern"]): r for r in rows}
    toks = [t for t in TOKENIZER_ORDER if any(k[0] == t[0] for k in by)]
    pats = []
    for r in rows:
        if r["pattern"] not in pats:
            pats.append(r["pattern"])
    def show(p):
        s = eval(p)  # patterns are stored with repr()
        names = {" ": "space", "\n": "newline", "\t": "tab", "\\": "backslash"}
        if s in names:
            return names[s]
        esc = {"#": r"\#", "$": r"\$", "%": r"\%", "&": r"\&", "_": r"\_", "{": r"\{", "}": r"\}",
               "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\\": r"\textbackslash{}"}
        return r"\texttt{" + "".join(esc.get(c, c) for c in s).replace(" ", r"\textvisiblespace{}") + "}"
    head = " & ".join(r"\rotatebox{90}{%s}" % lab for (_, lab, _) in toks)
    lines = [r"\begin{longtable}{@{}l" + "r" * len(toks) + "@{}}",
             r"\caption{Measured run-length modulus of every pattern under every tokenizer. Every entry"
             r" equals the prediction from static tokenizer data; entries that are not powers of two are"
             r" in bold.}\label{tab:full}\\",
             r"\toprule", "pattern & " + head + r" \\", r"\midrule", r"\endfirsthead",
             r"\toprule", "pattern & " + head + r" \\", r"\midrule", r"\endhead"]
    for p in pats:
        cells = []
        for (tid, _, _) in toks:
            r = by.get((tid, p))
            if r is None or not r["measured"]:
                cells.append("--")
                continue
            m = int(r["measured"])
            c = str(m) if is_pow2(m) else r"\textbf{%d}" % m
            if r["agree"] != "1":
                c += "*"
            cells.append(c)
        lines.append(show(p) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{longtable}"]
    with open(os.path.join(OUT, "tab_production_full.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- Fig. 3
PROBE_LAYER = 6


def fig_probe(rows, mrows, macros):
    acc = {}
    for r in rows:
        acc[(r["model"], r["pattern"], int(r["layer"]), int(r["m"]))] = (float(r["acc"]), float(r["acc_tokens_only"]), float(r["predicted"]), int(r["M"]))
    models = [("gpt2", "GPT-2", BLUE), ("pythia-160m", "Pythia-160m", ORANGE)]
    patterns = [p for p in [" ", "a", "!", "0", "-"] if any(k[1] == repr(p) for k in acc)]
    ms = sorted({k[3] for k in acc})
    n = len(patterns)
    fig, axs = plt.subplots(2, 3, figsize=(5.9, 3.7), sharey=True, sharex=True)
    fig.subplots_adjust(hspace=0.42, wspace=0.12)
    axes = list(axs.flat)[:n]
    xs = list(range(len(ms)))
    err = []
    handles = {}
    for ax, p in zip(axes, patterns):
        Ms = []
        for k, (mid, lab, col) in enumerate(models):
            keys = [(mid, repr(p), PROBE_LAYER, m) for m in ms]
            if not all(key in acc for key in keys):
                continue
            ys = [acc[key][0] for key in keys]
            pred = [acc[key][2] for key in keys]
            M = acc[keys[0]][3]
            Ms.append("%s %d" % ("GPT-2" if mid == "gpt2" else "Pythia", M))
            off = -0.15 if k == 0 else 0.15
            ax.plot([x + off for x in xs], pred, linestyle="none", marker="_", markersize=7, color=col, mew=1.6)
            h = ax.plot([x + off for x in xs], ys, linestyle="none", marker="o", markersize=3.4, color=col,
                        markeredgecolor="white", markeredgewidth=0.4)[0]
            handles[lab] = h
            err.extend(abs(a - b) for a, b in zip(ys, pred))
        ax.set_title("'%s'   (M: %s)" % ("space" if p == " " else p, ", ".join(Ms)), fontsize=7)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(m) for m in ms], fontsize=5.6)
        ax.set_ylim(-0.03, 1.05)
    for ax in axs[1]:
        ax.set_xlabel("modulus m", fontsize=7)
    leg = list(axs.flat)[-1]
    leg.axis("off")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=BLUE, marker="o", linestyle="none", markersize=4, label="GPT-2, probe"),
          Line2D([], [], color=BLUE, marker="_", linestyle="none", markersize=8, mew=1.6, label="GPT-2, gcd(m,M)/m"),
          Line2D([], [], color=ORANGE, marker="o", linestyle="none", markersize=4, label="Pythia-160m, probe"),
          Line2D([], [], color=ORANGE, marker="_", linestyle="none", markersize=8, mew=1.6, label="Pythia-160m, gcd(m,M)/m")]
    leg.legend(handles=hs, loc="center", fontsize=6.8, frameon=False)
    axs[0][0].set_ylabel("probe accuracy")
    axs[1][0].set_ylabel("probe accuracy")
    fig.savefig(os.path.join(OUT, "fig_probe.pdf"))
    plt.close(fig)
    if err:
        macros["ProbeMAE"] = "%.3f" % (sum(err) / len(err))
        macros["ProbeLayer"] = str(PROBE_LAYER)
    # strongest contrasts quoted in the text
    def get(mid, p, m):
        return acc.get((mid, repr(p), PROBE_LAYER, m), (float("nan"),) * 4)
    gaps = [abs(v[0] - v[1]) for k, v in acc.items() if k[2] == PROBE_LAYER]
    macros["ProbeTokGap"] = "%.3f" % (sum(gaps) / len(gaps))
    exposed = [v[0] for k, v in acc.items() if k[2] == PROBE_LAYER and v[2] == 1.0]
    macros["ProbeExposedMean"] = "%.2f" % (sum(exposed) / len(exposed))
    macros["ProbeExposedCount"] = str(len(exposed))
    macros["ProbeGptSpaceThree"] = "%.2f" % get("gpt2", " ", 3)[0]
    macros["ProbePythiaSpaceThree"] = "%.2f" % get("pythia-160m", " ", 3)[0]
    macros["ProbeGptDashThree"] = "%.2f" % get("gpt2", "-", 3)[0]
    macros["ProbeGptDashThirtytwo"] = "%.2f" % get("gpt2", "-", 32)[0]


def fig_probe_layers(rows):
    import numpy as np
    keys = sorted({(r["model"], r["pattern"]) for r in rows}, key=lambda k: (k[0], k[1]))
    ms = sorted({int(r["m"]) for r in rows})
    layers = sorted({int(r["layer"]) for r in rows})
    val = {(r["model"], r["pattern"], int(r["layer"]), int(r["m"])): float(r["acc"]) - float(r["predicted"]) for r in rows}
    n = len(keys)
    cols = min(5, n)
    nrows = (n + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(6.3, 1.55 * nrows + 0.3), squeeze=False)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
    for ax, (mod, pat) in zip(axes.flat, keys):
        Z = np.array([[val.get((mod, pat, L, m), np.nan) for m in ms] for L in layers])
        im = ax.imshow(Z, aspect="auto", cmap=cmap, vmin=-0.5, vmax=0.5, origin="lower")
        ax.set_title("%s, '%s'" % ("GPT-2" if mod == "gpt2" else "Pythia", "space" if pat == "' '" else eval(pat)), fontsize=6.5)
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels([str(m) for m in ms], fontsize=4.5)
        ax.set_yticks(range(0, len(layers), 3))
        ax.set_yticklabels([str(layers[i]) for i in range(0, len(layers), 3)], fontsize=5)
        ax.grid(False)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, pad=0.01)
    cb.ax.tick_params(labelsize=5)
    cb.set_label("accuracy minus prediction", fontsize=6)
    fig.savefig(os.path.join(OUT, "fig_probe_layers.pdf"))
    plt.close(fig)


def table_train(rows):
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{E4: mean accuracy over three seeds, in distribution ($n\le 96$) and under"
             r" extrapolation ($97\le n\le 384$), with the prediction $\gcd(m,M)/m$.}\label{tab:train}",
             r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
             r"tokenizer & target & in distr. & extrapol. & predicted \\", r"\midrule"]
    groups = defaultdict(list)
    order = []
    for r in rows:
        key = (r["task"], r["tokenizer"], int(r["m"]))
        if key not in groups:
            order.append(key)
        groups[key].append(r)
    for (task, tok, m) in order:
        g = groups[(task, tok, m)]
        idm = sum(float(r["acc_id"]) for r in g) / len(g)
        ood = sum(float(r["acc_ood"]) for r in g) / len(g)
        pred = float(g[0]["predicted_ood"])
        target = ("$n\\bmod %d$" % m) if task == "run-residue" else "$|w|\\bmod 2$"
        lines.append(r"%s & %s & %.2f & %.2f & %.2f \\" % (disp(tok, latex=True), target, idm, ood, pred))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(OUT, "tab_train.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def train_numbers(rows, macros):
    errs = [abs(float(r["acc_ood"]) - float(r["predicted_ood"])) for r in rows]
    macros["TrainMAE"] = "%.3f" % (sum(errs) / len(errs))
    macros["TrainRuns"] = str(len({(r["task"], r["tokenizer"], r["seed"]) for r in rows}))
    par = [r for r in rows if r["task"] == "length-parity"]
    def mean(tok):
        v = [float(r["acc_ood"]) for r in par if r["tokenizer"] == tok]
        return "%.2f" % (sum(v) / len(v)) if v else "nan"
    run = [r for r in rows if r["task"] == "run-residue"]
    def cell(tok_prefix, ms):
        v = [float(r["acc_ood"]) for r in run if r["tokenizer"].startswith(tok_prefix) and int(r["m"]) in ms]
        return "%.2f" % (sum(v) / len(v)) if v else "nan"
    macros["TrainBPEExposed"] = cell("BPE", (2, 4, 8))
    macros["TrainGreedySixExposed"] = cell("greedy {a..", (2, 3, 6))
    macros["TrainGreedyThreeModThree"] = cell("greedy {a,aaa}", (3,))
    idv = [float(r["acc_id"]) for r in run if r["tokenizer"].startswith("greedy {a,aaa}") and int(r["m"]) == 3]
    macros["TrainGreedyThreeModThreeID"] = "%.2f" % (sum(idv) / len(idv)) if idv else "nan"
    macros["TrainParityGreedy"] = mean("greedy all bigrams")
    macros["TrainParityBPE"] = mean("BPE all bigrams")
    macros["TrainParityChars"] = mean("chars")


def monotone_numbers(macros):
    path = os.path.join(DATA, "e2_monotone.json")
    if not os.path.exists(path):
        return
    d = json.load(open(path))
    macros["NonMonoMistral"] = fmt_int(d["mistral"]["nonmonotone"])
    macros["NonMonoLlama"] = fmt_int(d["llama2"]["nonmonotone"])
    macros["MonoListsClean"] = str(sum(1 for v in d.values() if v["nonmonotone"] == 0))
    macros["MonoListsAll"] = str(len(d))


def semantics_numbers(macros):
    path = os.path.join(DATA, "e2b_semantics.json")
    if not os.path.exists(path):
        return
    d = json.load(open(path))
    macros["SemDistinctMin"] = fmt_int(min(v["distinct_chunks"] for v in d.values()))
    macros["SemDistinctMax"] = fmt_int(max(v["distinct_chunks"] for v in d.values()))
    macros["SemMismatches"] = str(sum(v["mismatches"] for v in d.values()))


TOK_DISPLAY = {"greedy {a..a^6} (M=6)": ("greedy {a,...,a$^6$} (M=6)", r"greedy $\{a,\dots,a^6\}$ ($M=6$)"),
               "greedy {a,aaa} (M=3)": ("greedy {a,aaa} (M=3)", r"greedy $\{a,aaa\}$ ($M=3$)"),
               "BPE doubling (M=8)": ("BPE doubling (M=8)", r"BPE doubling ($M=8$)"),
               "chars (M=1)": ("chars (M=1)", r"characters ($M=1$)"),
               "chars": ("chars", "characters"),
               "BPE all bigrams": ("BPE all bigrams", "BPE, all bigrams"),
               "greedy all bigrams": ("greedy all bigrams", "greedy, all bigrams")}


def disp(name, latex=False):
    return TOK_DISPLAY.get(name, (name, name))[1 if latex else 0]


# ---------------------------------------------------------------- Fig. 4
def fig_train(rows, macros):
    run = [r for r in rows if r["task"] == "run-residue"]
    par = [r for r in rows if r["task"] == "length-parity"]
    toks = []
    for r in run:
        if r["tokenizer"] not in toks:
            toks.append(r["tokenizer"])
    ms = sorted({int(r["m"]) for r in run})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.9, 2.2), gridspec_kw=dict(width_ratios=[3.2, 1.1]))
    width = 0.8 / max(1, len(toks))
    colors = [INK2, BLUE, ORANGE, AQUA]
    for k, t in enumerate(toks):
        means, preds = [], []
        for m in ms:
            vals = [float(r["acc_ood"]) for r in run if r["tokenizer"] == t and int(r["m"]) == m]
            means.append(sum(vals) / len(vals))
            preds.append(float(next(r["predicted_ood"] for r in run if r["tokenizer"] == t and int(r["m"]) == m)))
        xs = [i + (k - (len(toks) - 1) / 2) * width for i in range(len(ms))]
        ax1.bar(xs, means, width * 0.92, color=colors[k % 4], label=disp(t), linewidth=0)
        ax1.plot(xs, preds, linestyle="none", marker="_", color=INK, markersize=6, mew=1.2)
    ax1.set_xticks(range(len(ms)))
    ax1.set_xticklabels(["n mod %d" % m for m in ms])
    ax1.set_ylabel("accuracy, n in [97,384]")
    ax1.set_ylim(0, 1.05)
    ax1.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.32), fontsize=6.5, columnspacing=1.0)
    ptoks = []
    for r in par:
        if r["tokenizer"] not in ptoks:
            ptoks.append(r["tokenizer"])
    for k, t in enumerate(ptoks):
        vals = [float(r["acc_ood"]) for r in par if r["tokenizer"] == t]
        pred = float(next(r["predicted_ood"] for r in par if r["tokenizer"] == t))
        ax2.bar([k], [sum(vals) / len(vals)], 0.7, color=[INK2, BLUE, ORANGE][k % 3], linewidth=0)
        ax2.plot([k], [pred], marker="_", color=INK, markersize=9, mew=1.2)
        ax2.plot([k] * len(vals), vals, linestyle="none", marker="o", markersize=2.2, color=INK, alpha=0.6)
    ax2.set_xticks(range(len(ptoks)))
    ax2.set_xticklabels([t.replace(" all bigrams", "\nbigrams").replace("chars", "chars") for t in ptoks], fontsize=6.3)
    ax2.set_title("|w| mod 2, |w| in [97,384]", fontsize=7)
    ax2.set_ylim(0, 1.05)
    fig.savefig(os.path.join(OUT, "fig_train.pdf"))
    plt.close(fig)


def group_tex(name):
    """'Z4' -> $\\mathbb{Z}_{4}$, 'S3' -> $S_3$, 'Z2xZ2' -> $\\mathbb{Z}_2^2$."""
    if name == "Z2xZ2":
        return "$\\mathbb{Z}_2^2$"
    if name.startswith("Z"):
        return "$\\mathbb{Z}_{%s}$" % name[1:]
    if name[0] in "SADQ" and name[1:].isdigit():
        return "$%s_{%s}$" % (name[0], name[1:])
    return name


# ---------------------------------------------------------------- E1 table
def e1_numbers(macros):
    path = os.path.join(DATA, "e1_summary.json")
    if not os.path.exists(path):
        return
    d = json.load(open(path))
    t = d["e1a_total"]
    macros["EoneLists"] = fmt_int(t.get("lists", 0))
    macros["EoneAperiodic"] = fmt_int(t.get("aperiodic", 0))
    macros["EoneOK"] = fmt_int(min(t.get("ok_cyclic2", 0), t.get("ok_aperiodicity", 0), t.get("ok_maxorder", 0)))
    b = d["e1b"]
    macros["EoneBLists"] = fmt_int(b.get("pair_rank", 0) + b.get("token_rank", 0))
    macros["EoneBTokenRank"] = fmt_int(b.get("token_rank", 0))
    c = d["e1c"]
    macros["EoneCCases"] = fmt_int(c["cases"])
    macros["EoneCAgree"] = fmt_int(c["agree"])
    macros["EoneCLong"] = fmt_int(c["long_root_cases"])
    g = d["e1a_group_names"]
    macros["EoneGroupTypes"] = ", ".join(sorted(g, key=lambda s: int(s[1:]) if s[1:].isdigit() else 999))
    rows = []
    path2 = os.path.join(DATA, "e1d_groups.csv")
    if os.path.exists(path2):
        rows = list(csv.DictReader(open(path2)))
    for r in rows:
        names = sorted(k for k, v in r.items() if k not in ("search", "vocabularies") and v)
        if r["search"].startswith("exhaustive"):
            macros["EoneDExhaustiveVocab"] = fmt_int(int(r["vocabularies"]))
            macros["EoneDExhaustiveGroups"] = ", ".join(group_tex(n) for n in names)
        else:
            macros["EoneDRandomVocab"] = fmt_int(int(r["vocabularies"]))
            nonab = [n for n in names if not n.startswith("Z")]
            macros["EoneDRandomNonabelian"] = ", ".join(group_tex(n) for n in nonab)
            macros["EoneDRandomAll"] = ", ".join(group_tex(n) for n in names)
    a5 = d.get("a5", {})
    macros["AfiveOrder"] = str(a5.get("group_order", ""))
    macros["AfiveTokens"] = str(a5.get("vocabulary_size", ""))
    macros["AfiveLetters"] = str(a5.get("alphabet_size", ""))


REQUIRED = ["EoneLists", "EoneAperiodic", "EoneOK", "EoneBLists", "EoneBTokenRank", "EoneCCases", "EoneCAgree",
            "EoneCLong", "EoneGroupTypes", "EoneDExhaustiveVocab", "EoneDExhaustiveGroups", "EoneDRandomVocab",
            "EoneDRandomNonabelian", "EoneDRandomAll", "AfiveOrder", "AfiveTokens", "AfiveLetters", "ProdPairs",
            "ProdAgree", "ProdTokenizers", "ProdBPEPairs", "ProdBPENonPow", "ProdBPECounters", "ProdMaxBPE",
            "ProbeMAE", "ProbeLayer", "ProbeGptSpaceThree", "ProbePythiaSpaceThree", "ProbeGptDashThree",
            "ProbeGptDashThirtytwo", "ProbeTokGap", "ProbeExposedMean", "ProbeExposedCount", "TrainMAE", "TrainRuns", "TrainParityGreedy", "TrainParityBPE",
            "TrainParityChars", "TrainBPEExposed", "TrainGreedySixExposed", "TrainGreedyThreeModThree",
            "TrainGreedyThreeModThreeID", "SemDistinctMin", "SemDistinctMax", "SemMismatches", "NonMonoMistral",
            "NonMonoLlama", "MonoListsClean", "MonoListsAll", "ProdNonMonoRows"]


def write_macros(macros):
    missing = [k for k in REQUIRED if k not in macros]
    if missing:
        print("WARNING: no data yet for", missing)
    for k in missing:
        macros[k] = "\\textbf{??}"
    with open(os.path.join(OUT, "numbers.tex"), "w") as f:
        f.write("% generated by figures/make_figures.py -- do not edit\n")
        for k in sorted(macros):
            f.write("\\newcommand{\\%s}{%s}\n" % (k, macros[k]))


def main():
    os.makedirs(OUT, exist_ok=True)
    macros = {}
    e1_numbers(macros)
    rows = read_csv("e2_production.csv")
    if rows:
        fig_production(rows, macros)
        table_production(rows, macros)
        table_production_full(rows)
    prows, mrows = read_csv("e3_probe.csv"), read_csv("e3_moduli.csv")
    if prows:
        fig_probe(prows, mrows, macros)
        fig_probe_layers(prows)
    trows = read_csv("e4_train.csv")
    if trows:
        fig_train(trows, macros)
        table_train(trows)
        train_numbers(trows, macros)
    semantics_numbers(macros)
    monotone_numbers(macros)
    write_macros(macros)
    print("wrote", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
