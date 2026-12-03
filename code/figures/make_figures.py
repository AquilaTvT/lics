"""Build every figure, table and number used in the paper from data/ only.

The vector plots, TeX tables and numerical macros are written to figures/out/.
Usage: python figures/make_figures.py
"""

import ast
import csv
import json
import os
from collections import Counter, defaultdict
from itertools import product
from math import gcd

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "out")
plt.style.use(os.path.join(HERE, "aquila.mplstyle"))

BLUE, ORANGE = "#336684", "#DBAC70"
DEVIATION = LinearSegmentedColormap.from_list(
    "accuracy_difference", ["#A95424", "#FCFAF6", "#336684"]
)
INK, INK2 = "#191919", "#666666"

TOKENIZER_ORDER = [
    ("r50k_base", "r50k", "BPE, token rank"),
    ("p50k_base", "p50k", "BPE, token rank"),
    ("cl100k_base", "cl100k", "BPE, token rank"),
    ("o200k_base", "o200k", "BPE, token rank"),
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
# Letters, digit handling, whitespace, punctuation and repeated multi-letter patterns.
GRID_PATTERNS = [" ", "\n", "a", "i", "0", "-", "=", ".", "!", "_", "ha", "na", "ab"]


def read_csv(name):
    path = os.path.join(DATA, name)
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
                txtc = INK if t <= 0.65 else "white"
            else:
                face, txtc = ORANGE, INK
            ax.add_patch(plt.Rectangle((j, i), 0.94, 0.9, facecolor=face, edgecolor="white", linewidth=0))
            mark = "" if r["agree"] == "1" else "*"
            ax.text(j + 0.47, i + 0.45, "%d%s" % (m, mark), ha="center", va="center", fontsize=7.6, color=txtc)
    ax.set_xlim(0, len(GRID_PATTERNS))
    ax.set_ylim(len(present), 0)
    ax.set_xticks([j + 0.47 for j in range(len(GRID_PATTERNS))])
    ax.set_xticklabels([{" ": "sp", "\n": "nl"}.get(p, p) for p in GRID_PATTERNS], fontfamily="monospace", fontsize=8)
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
    handles = [Patch(facecolor="#f4f4f4", label="period 1"),
               Patch(facecolor=BLUE, label="power of two > 1"),
               Patch(facecolor=ORANGE, label="other period")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.02), ncol=3, fontsize=7,
              handlelength=1.2, columnspacing=1.2)
    fig.savefig(os.path.join(OUT, "fig_production.pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def table_production(rows, macros):
    groups = defaultdict(list)
    for r in rows:
        groups[r["tokenizer"]].append(r)
    lines = [r"\begin{tabular}{@{}llrrrl@{}}", r"\toprule",
             r"Tokenizer & Segmentation & Matched/tested & \# with $p>1$ & Max. $p$ & $p\ne 2^j$ (source) \\", r"\midrule"]
    total = agree = 0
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
        lines.append(r"%s & %s & %d/%d & %d & %d & %s \\" % (label, fam, a, len(rs), cnt, mx, oddtxt or "--"))
        total += len(rs)
        agree += a
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(OUT, "tab_production.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    sources = Counter(r["source"] for r in rows)
    macros["ProdOtherPairs"] = fmt_int(total - sources["bpe-spectrum"])
    macros["ProdUnigramPairs"] = fmt_int(sources["unigram-rate"])
    macros["ProdChunkPairs"] = fmt_int(sources["regex-chunker"] + sources["pretokenizer-chunker"])
    macros["ProdWordpiecePairs"] = fmt_int(sources["wordpiece-greedy"])
    macros["ProdRemovedPairs"] = fmt_int(sources["removed"])
    macros["ProdAddedPairs"] = fmt_int(sources["added-tokens"])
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
        s = ast.literal_eval(p)  # patterns are stored with repr()
        names = {" ": "space", "\n": "newline", "\t": "tab", "\\": "backslash"}
        if s in names:
            return names[s]
        esc = {"#": r"\#", "$": r"\$", "%": r"\%", "&": r"\&", "_": r"\_", "{": r"\{", "}": r"\}",
               "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\\": r"\textbackslash{}"}
        return r"\texttt{" + "".join(esc.get(c, c) for c in s).replace(" ", r"\textvisiblespace{}") + "}"
    head = " & ".join(r"\rotatebox{90}{%s}" % lab for (_, lab, _) in toks)
    lines = [r"\begin{longtable}{@{}l" + "r" * len(toks) + "@{}}",
             r"\caption{Least measured signature period for each pattern and tokenizer in the sampled length window. Each entry"
             r" agrees with the predictor used for that pair. Periods other than powers of two are"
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


def fig_probe(rows, macros):
    acc = {}
    for r in rows:
        key = (r["model"], r["pattern"], int(r["layer"]), int(r["m"]))
        acc[key] = (float(r["acc"]), float(r["acc_tokens_only"]), float(r["predicted"]), int(r["M"]))
    models = [("gpt2", "GPT-2"), ("pythia-160m", "Pythia-160m")]
    patterns = [" ", "a", "!", "0", "-"]
    ms = sorted({k[3] for k in acc})
    fig, axes = plt.subplots(2, 1, figsize=(5.9, 3.35))
    fig.subplots_adjust(left=0.25, right=0.97, top=0.92, bottom=0.19, hspace=0.32)
    norm = Normalize(-0.25, 0.25)
    err = []
    for ax, (model, label) in zip(axes, models):
        residuals, ylabels = [], []
        for i, pattern in enumerate(patterns):
            values = [acc[model, repr(pattern), PROBE_LAYER, m] for m in ms]
            M = values[0][3]
            ylabels.append("%s   (%d)" % ("space" if pattern == " " else pattern, M))
            residuals.append([v[0] - v[2] for v in values])
            err.extend(abs(x) for x in residuals[-1])
            for j, (m, (probe, _, reference, _)) in enumerate(zip(ms, values)):
                ax.text(j, i, "%.2f" % probe, ha="center", va="center", fontsize=7.8,
                        color="white" if abs(probe - reference) > 0.20 else INK,
                        fontweight="bold" if M % m == 0 else "normal")
        mesh = ax.pcolormesh(np.arange(len(ms) + 1) - 0.5, np.arange(len(patterns) + 1) - 0.5,
                             residuals, cmap=DEVIATION, norm=norm, edgecolors="white", linewidth=0.65)
        ax.set_xlim(-0.5, len(ms) - 0.5)
        ax.set_ylim(len(patterns) - 0.5, -0.5)
        ax.set_yticks(range(len(patterns)), ylabels, fontfamily="monospace", fontsize=7.2)
        ax.set_xticks(range(len(ms)), ms, fontsize=8)
        ax.tick_params(length=0)
        ax.set_title(label, loc="left", fontweight="bold", pad=3)
        ax.set_frame_on(False)
        ax.grid(False)
    axes[0].tick_params(labelbottom=False)
    axes[1].set_xlabel("target modulus $m$", labelpad=2)
    cax = fig.add_axes([0.60, 0.037, 0.32, 0.026])
    cbar = fig.colorbar(mesh, cax=cax, orientation="horizontal",
                        ticks=[-0.25, 0., 0.25], extend="neither")
    cbar.ax.tick_params(length=2, labelsize=7, pad=1)
    cbar.outline.set_linewidth(0.4)
    fig.text(0.57, 0.048, "accuracy minus reference", ha="right", va="center", fontsize=8)
    fig.savefig(os.path.join(OUT, "fig_probe.pdf"), metadata={"CreationDate": None})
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
    macros["ProbeExposedMean"] = "%.3f" % (sum(exposed) / len(exposed))
    macros["ProbeExposedCount"] = str(len(exposed))
    macros["ProbeGptSpaceThree"] = "%.2f" % get("gpt2", " ", 3)[0]
    macros["ProbePythiaSpaceThree"] = "%.2f" % get("pythia-160m", " ", 3)[0]
    macros["ProbePythiaDashThree"] = "%.2f" % get("pythia-160m", "-", 3)[0]
    macros["ProbeGptDashThree"] = "%.2f" % get("gpt2", "-", 3)[0]
    macros["ProbeGptDashThirtytwo"] = "%.2f" % get("gpt2", "-", 32)[0]
    # GPT-2 against Pythia: pairs whose two tokenizers give the same reference vs not
    same, diff = [], []
    for (mid, p, layer, m), v in acc.items():
        if mid == "gpt2" and layer == PROBE_LAYER:
            w = acc[("pythia-160m", p, layer, m)]
            (same if v[2] == w[2] else diff).append(abs(v[0] - w[0]))
    macros["ProbeSameRefCount"] = str(len(same))
    macros["ProbeSameRefMaxGap"] = "%.2f" % max(same)
    macros["ProbeDiffRefCount"] = str(len(diff))
    macros["ProbeDiffRefMinGap"] = "%.2f" % min(diff)
    macros["ProbeDiffRefMeanGap"] = "%.2f" % (sum(diff) / len(diff))


def fig_probe_layers(rows):
    ms = sorted({int(r["m"]) for r in rows})
    layers = sorted({int(r["layer"]) for r in rows})
    patterns = [" ", "a", "!", "0", "-"]
    models = [("gpt2", "GPT-2"), ("pythia-160m", "Pythia-160m")]
    values = {(r["model"], r["pattern"], int(r["layer"]), int(r["m"])):
              float(r["acc"]) - float(r["predicted"]) for r in rows}
    fig, axes = plt.subplots(2, 5, figsize=(6.1, 2.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.12, right=0.99, top=0.90, bottom=0.30,
                        hspace=0.10, wspace=0.07)
    # A common scale spans the measured deviations across both models and every layer.
    lim = np.ceil(10 * max(abs(d) for d in values.values())) / 10
    for i, (model, label) in enumerate(models):
        for j, p in enumerate(patterns):
            ax = axes[i, j]
            data = [[values[model, repr(p), layer, m] for m in ms] for layer in layers]
            mesh = ax.pcolormesh(data, cmap=DEVIATION, vmin=-lim, vmax=lim)
            if i == 0:
                ax.set_title("space" if p == " " else p, fontfamily="monospace", pad=3)
            if j == 0:
                ax.set_ylabel(label + "\nlayer", fontsize=8)
            y_ticks = [0, 6, 12]
            ax.set_yticks([k + 0.5 for k in y_ticks], [layers[k] for k in y_ticks])
            tick_indices = [0, 3, 6, 9, 11]
            ax.set_xticks([j + 0.5 for j in tick_indices], [ms[j] for j in tick_indices])
            ax.tick_params(labelsize=6.8, length=1.8, pad=1.4)
            ax.grid(False)
    fig.text(0.555, 0.195, "target modulus $m$", ha="center", fontsize=8)
    cax = fig.add_axes([0.58, 0.095, 0.35, 0.03])
    fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=[-lim, 0, lim])
    cax.tick_params(length=2, labelsize=7)
    fig.text(0.55, 0.108, "accuracy minus reference", ha="right", va="center", fontsize=8)
    fig.savefig(os.path.join(OUT, "fig_probe_layers.pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def table_train(rows):
    lines = [r"\begin{table}[!htbp]", r"\centering", r"\small",
             r"\caption{Mean accuracy over three seeds, in distribution ($n\le 96$) and under"
             r" extrapolation ($97\le n\le 384$). The reference is $\gcd(m,M)/m$ for run residues. For length parity it is $1/2$ for characters and BPE, and $1$ for greedy bigram matching.}\label{tab:train}",
             r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
             r"tokenizer & target & Train range & Longer lengths & Reference \\", r"\midrule"]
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
    d = json.load(open(path))
    if set(d) != {tid for tid, _, family in TOKENIZER_ORDER if family == "BPE, pair rank"}:
        raise ValueError("Incomplete set of HF merge-list checks")
    macros["NonMonoMistral"] = fmt_int(d["mistral"]["nonmonotone"])
    macros["NonMonoLlama"] = fmt_int(d["llama2"]["nonmonotone"])
    macros["MonoListsClean"] = str(sum(1 for v in d.values() if v["nonmonotone"] == 0))
    macros["MonoListsAll"] = str(len(d))


def semantics_numbers(macros):
    path = os.path.join(DATA, "e2b_semantics.json")
    d = json.load(open(path))
    if set(d) != {tid for tid, _, family in TOKENIZER_ORDER if family == "BPE, token rank"}:
        raise ValueError("Incomplete set of token-rank semantics checks")
    if any(not 0 < v["distinct_chunks"] <= v["chunks"] or v["mismatches"] for v in d.values()):
        raise ValueError("Token-rank semantics checks failed")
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
def fig_train(rows):
    run = [r for r in rows if r["task"] == "run-residue"]
    parity = [r for r in rows if r["task"] == "length-parity"]
    tokenizers = ["chars (M=1)", "BPE doubling (M=8)", "greedy {a,aaa} (M=3)", "greedy {a..a^6} (M=6)"]
    ms = sorted({int(r["m"]) for r in run})
    fig, axes = plt.subplots(1, 5, sharey=True, figsize=(6.1, 2.05),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.08]})
    fig.subplots_adjust(left=0.07, right=0.99, top=0.76, bottom=0.34, wspace=0.18)

    def seed_marks(ax, k, group):
        vals = [float(r["acc_ood"]) for r in group]
        offsets = np.linspace(-0.16, 0.16, len(vals))
        ax.plot(k + offsets, vals, linestyle="none", marker="o", markersize=3,
                markeredgewidth=0.35, markeredgecolor=BLUE, color="#8CB5C7", zorder=3)
        ax.plot(k, np.mean(vals), linestyle="none", marker="D", markersize=3,
                markeredgecolor=BLUE, markeredgewidth=0.4, color=BLUE, zorder=4)
        ax.plot(k, float(group[0]["predicted_ood"]), linestyle="none", marker="_",
                markersize=9, color="#86501F", markeredgewidth=1.4, zorder=2)
    titles = { "chars (M=1)": "Characters\n$M=1$",
               "BPE doubling (M=8)": "BPE\n$M=8$",
               "greedy {a,aaa} (M=3)": "Greedy\n$M=3$",
               "greedy {a..a^6} (M=6)": "Greedy\n$M=6$" }
    for ax, tok in zip(axes, tokenizers):
        for j, m in enumerate(ms):
            seed_marks(ax, j, [r for r in run if r["tokenizer"] == tok and int(r["m"]) == m])
        ax.set_title(titles[tok], fontsize=8)
        ax.set_xticks(range(len(ms)), ms)
        ax.set_xlim(-0.6, len(ms) - 0.4)
    ptoks = ["chars", "BPE all bigrams", "greedy all bigrams"]
    for j, tok in enumerate(ptoks):
        seed_marks(axes[-1], j, [r for r in parity if r["tokenizer"] == tok])
    axes[-1].set_xticks(range(len(ptoks)), ["char.", "BPE", "gr."])
    axes[-1].set_xlim(-0.55, len(ptoks) - 0.45)
    axes[-1].set_title("Random words\nlength parity", fontsize=8)
    axes[0].set_ylabel("test accuracy")
    axes[0].set_yticks([0, 0.5, 1])
    axes[0].set_ylim(-0.05, 1.07)
    for ax in axes:
        ax.tick_params(labelsize=7.5, pad=2)
    fig.text(0.435, 0.175, "(a) Run length modulo $m$", ha="center", fontsize=8)
    fig.text(0.91, 0.175, "(b) Tokenizer", ha="center", fontsize=8)
    handles = [Line2D([], [], marker="o", linestyle="none", color="#8CB5C7", markersize=4, label="seed"),
               Line2D([], [], marker="D", linestyle="none", color=BLUE, markersize=3.5, label="mean"),
               Line2D([], [], marker="_", linestyle="none", color="#86501F", markersize=9,
                      markeredgewidth=1.4, label="reference")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.savefig(os.path.join(OUT, "fig_train.pdf"), metadata={"CreationDate": None})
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
    d = json.load(open(path))
    t, b, c = d["e1a_total"], d["e1b"], d["e1c"]
    checks = ("ok_cyclic2", "ok_aperiodicity", "ok_maxorder", "ok_multiplicities")
    levels = read_csv("e1a_by_k.csv")
    if d["K"] != 5 or [int(r["k"]) for r in levels] != list(range(1, 6)):
        raise ValueError("E1a requires all five enumeration depths")
    for r in levels:
        if any(int(r[key]) != int(r["lists"]) for key in checks):
            raise ValueError(f"E1a check failed at depth {r['k']}")
    for key in ("lists", "aperiodic", *checks):
        if t[key] != sum(int(r[key]) for r in levels):
            raise ValueError(f"E1a totals disagree for {key}")
    if t["lists"] != 308816 or b["pair_rank"] != 3000 or b["token_rank"] != 1000:
        raise ValueError("Incomplete E1 schedule enumeration or sample")
    random_lists = b["pair_rank"] + b["token_rank"]
    if any(b[key] != random_lists for key in checks):
        raise ValueError("E1b did not pass all four independent checks")
    if (c["cases"] != 3000 or c["agree"] != c["cases"] or d["e1c_disagreements"]
            or c["long_root_period1"] != c["long_root_cases"]):
        raise ValueError("E1c period observations incomplete or inconsistent")
    macros["EoneLists"] = fmt_int(t["lists"])
    macros["EoneAperiodic"] = fmt_int(t["aperiodic"])
    macros["EoneOK"] = fmt_int(t["lists"])
    macros["EoneBLists"] = fmt_int(random_lists)
    macros["EoneBTokenRank"] = fmt_int(b.get("token_rank", 0))
    macros["EoneCCases"] = fmt_int(c["cases"])
    macros["EoneCAgree"] = fmt_int(c["agree"])
    macros["EoneCNontrivial"] = fmt_int(c["nontrivial_pred"])
    macros["EoneCLong"] = fmt_int(c["long_root_cases"])
    g = d["e1a_group_names"]
    macros["EoneGroupTypes"] = ", ".join(group_tex(n) for n in sorted(g, key=lambda s: int(s[1:])))
    rows = read_csv("e1d_groups.csv")
    sizes = {r["search"]: int(r["vocabularies"]) for r in rows}
    if len(rows) != 2 or sizes != {"exhaustive_len2-3_ab": 4096, "random": 6000}:
        raise ValueError("Incomplete greedy vocabulary search")
    for r in rows:
        names = sorted(k for k, v in r.items() if k not in ("search", "vocabularies", "skipped_large")
                       and v and int(v) > 0)
        if r["search"].startswith("exhaustive"):
            macros["GreedyExhaustiveTwo"] = fmt_int(int(r["Z2"]))
            macros["GreedyExhaustiveThree"] = fmt_int(int(r["Z3"]))
            macros["EoneDExhaustiveVocab"] = fmt_int(int(r["vocabularies"]))
            macros["EoneDExhaustiveGroups"] = ", ".join(group_tex(n) for n in names)
        else:
            macros["GreedyRandomSymThree"] = fmt_int(int(r.get("S3") or 0))
            macros["GreedyRandomSymFour"] = fmt_int(int(r.get("S4") or 0))
            macros["EoneDRandomVocab"] = fmt_int(int(r["vocabularies"]))
            nonab = [n for n in names if not n.startswith(("Z", "abelian("))]
            macros["EoneDRandomNonabelian"] = ", ".join(group_tex(n) for n in nonab)
            macros["EoneDRandomAll"] = ", ".join(group_tex(n) for n in names)
    a5 = d["a5"]
    if a5["group_order"] != 60 or a5["induced"] != {"x": [2, 3, 1, 4, 5], "y": [2, 3, 4, 5, 1]}:
        raise ValueError("The constructed generators do not certify A5")
    macros["AfiveOrder"] = str(a5["group_order"])
    macros["AfiveTokens"] = str(a5["vocabulary_size"])
    macros["AfiveLetters"] = str(a5["alphabet_size"])


def e1e_numbers(macros):
    """Languages through schedules: criterion (ii) against star-freeness of the image (iii)."""
    d = json.load(open(os.path.join(DATA, "e1e_languages.json")))
    if d["quick"] or d["languages_part_a"] != 1500 or d["automata_part_b"] != 1500:
        raise ValueError("E1e must be the full run")
    if d["skipped"] or d["compared"] != d["pairs"] or d["agree"] != d["compared"]:
        raise ValueError("E1e found a disagreement or skipped a pair")
    if d["bigram_characterisation_holds"] != d["schedules_checked_for_bigrams"]:
        raise ValueError("E1e: the image of a schedule is not the bigram-local language")
    rows = read_csv("e1e_languages.csv")
    if len(rows) != d["pairs"] or any(r["agree"] != "1" for r in rows):
        raise ValueError("E1e table and summary disagree")
    macros["EoneEPairs"] = fmt_int(d["pairs"])
    macros["EoneETrue"] = fmt_int(d["criterion_true"])
    macros["EoneEFalse"] = fmt_int(d["criterion_false"])
    macros["EoneELanguages"] = fmt_int(d["languages_part_a"])
    macros["EoneEAutomata"] = fmt_int(d["automata_part_b"])
    macros["EoneEInfinite"] = fmt_int(d["random_automata_infinite"])
    macros["EoneESchedules"] = fmt_int(d["schedules_checked_for_bigrams"])
    macros["EoneEMaxMonoid"] = fmt_int(d["largest_syntactic_monoid"])


REQUIRED = ["EoneLists", "EoneAperiodic", "EoneOK", "EoneBLists", "EoneBTokenRank", "EoneCCases", "EoneCAgree",
            "EoneCLong", "EoneCNontrivial", "EoneGroupTypes", "EoneDExhaustiveVocab", "EoneDExhaustiveGroups", "EoneDRandomVocab",
            "EoneDRandomNonabelian", "EoneDRandomAll", "AfiveOrder", "AfiveTokens", "AfiveLetters", "ProdPairs",
            "ProdAgree", "ProdTokenizers", "ProdBPEPairs", "ProdBPENonPow", "ProdBPECounters", "ProdMaxBPE",
            "ProbeMAE", "ProbeLayer", "ProbeGptSpaceThree", "ProbePythiaSpaceThree", "ProbePythiaDashThree", "ProbeGptDashThree",
            "ProbeGptDashThirtytwo", "ProbeTokGap", "ProbeExposedMean", "ProbeExposedCount", "ProbeSameRefCount",
            "ProbeSameRefMaxGap", "ProbeDiffRefCount", "ProbeDiffRefMinGap", "ProbeDiffRefMeanGap", "TrainMAE", "TrainRuns", "TrainParityGreedy", "TrainParityBPE",
            "TrainParityChars", "TrainBPEExposed", "TrainGreedySixExposed", "TrainGreedyThreeModThree",
            "TrainGreedyThreeModThreeID", "SemDistinctMin", "SemDistinctMax", "SemMismatches", "NonMonoMistral",
            "NonMonoLlama", "MonoListsClean", "MonoListsAll", "ProdNonMonoRows", "EoneEPairs", "EoneETrue",
            "EoneEFalse", "EoneELanguages", "EoneEAutomata", "EoneEInfinite", "EoneESchedules", "EoneEMaxMonoid"]


def write_macros(macros):
    missing = [k for k in REQUIRED if macros.get(k, "") in ("", "nan")]
    if missing:
        raise ValueError("Missing paper results: " + ", ".join(missing))
    with open(os.path.join(OUT, "numbers.tex"), "w") as f:
        f.write("% generated by figures/make_figures.py -- do not edit\n")
        for k in sorted(macros):
            f.write("\\newcommand{\\%s}{%s}\n" % (k, macros[k]))


def require_grid(name, rows, columns, expected):
    actual = [tuple(r[k] for k in columns) for r in rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError(f"{name}: missing, duplicate or unexpected experimental conditions")


def validate_measurements(rows, prows, trows):
    tokens = [t[0] for t in TOKENIZER_ORDER]
    patterns = [chr(c) for c in range(33, 127)] + [" ", "\n", "\t", "ab", "ha", "xo", "01",
                                                    "10", "..", "-=", "lo", "ab ", "na"]
    require_grid("E2", rows, ("tokenizer", "pattern"), set(product(tokens, map(repr, patterns))))
    sources = {"bpe-spectrum", "pretokenizer-chunker", "regex-chunker", "bpe-nonmonotone-greedy",
               "added-tokens", "wordpiece-greedy", "unigram-rate", "removed"}
    for r in rows:
        measured = int(r["measured"])
        if (measured < 1 or measured != int(r["predicted"]) or r["agree"] != "1"
                or r["source"] not in sources or (r["source"] == "bpe-spectrum" and not is_pow2(measured))):
            raise ValueError(f"E2 result requires review: {r['tokenizer']}, {r['pattern']}")

    models, patterns = ["gpt2", "pythia-160m"], list(map(repr, [" ", "a", "!", "0", "-"]))
    ms = [2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 24, 32]
    modrows = read_csv("e3_moduli.csv")
    require_grid("E3 moduli", modrows, ("model", "pattern"), set(product(models, patterns)))
    periods = {(r["model"], r["pattern"]): int(r["M"]) for r in modrows}
    require_grid("E3 scores", prows, ("model", "pattern", "layer", "m"),
                 set(product(models, patterns, map(str, range(13)), map(str, ms))))
    for r in prows:
        m, period = int(r["m"]), periods[r["model"], r["pattern"]]
        if (period < 1 or int(r["M"]) != period or float(r["predicted"]) != gcd(m, period)/m
                or not all(0 <= float(r[k]) <= 1 for k in ("acc", "acc_tokens_only"))):
            raise ValueError(f"E3 scores or residue reference invalid: {r}")

    seeds = sorted({r["seed"] for r in trows})
    if len(seeds) != 3:
        raise ValueError("E4 requires three seeds for every tokenizer")
    periods = {"chars (M=1)": 1, "BPE doubling (M=8)": 8, "greedy {a,aaa} (M=3)": 3,
               "greedy {a..a^6} (M=6)": 6}
    parity = {"chars": 0.5, "BPE all bigrams": 0.5, "greedy all bigrams": 1.0}
    expected = set(product(["length-parity"], parity, seeds, ["2"]))
    expected.update(product(["run-residue"], periods, seeds, ["2", "3", "4", "6", "8"]))
    require_grid("E4 scores", trows, ("task", "tokenizer", "seed", "m"), expected)
    for r in trows:
        name, m = r["tokenizer"], int(r["m"])
        reference = parity[name] if r["task"] == "length-parity" else gcd(m, periods[name])/m
        if float(r["predicted_ood"]) != reference or not all(0 <= float(r[k]) <= 1 for k in ("acc_id", "acc_ood")):
            raise ValueError(f"E4 scores or reference invalid: {r}")


def main():
    os.makedirs(OUT, exist_ok=True)
    macros = {}
    rows, prows, trows = (read_csv(f) for f in ("e2_production.csv", "e3_probe.csv", "e4_train.csv"))
    validate_measurements(rows, prows, trows)
    e1_numbers(macros)
    e1e_numbers(macros)
    semantics_numbers(macros)
    monotone_numbers(macros)
    fig_production(rows, macros)
    table_production(rows, macros)
    table_production_full(rows)
    fig_probe(prows, macros)
    fig_probe_layers(prows)
    fig_train(trows)
    table_train(trows)
    train_numbers(trows, macros)
    write_macros(macros)
    print("wrote", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
