# tokcount — counters hidden in subword tokenizers

Code and data for the paper *What Tokenizers Count: The Spectrum of Byte-Pair Encoding*.

The BPE schedules and greedy vocabularies in the library define subsequential transducers.
The transition monoid of each minimal transducer records how character strings act on
its states. This package builds the minimal transducer of a tokenizer,
finds its maximal subgroups, computes the counting spectrum of a byte-pair-encoding merge list
directly from the merge list, and measures run-length moduli of production
tokenizers.

## Install

```
pip install -r requirements.txt          # Python >= 3.10; a CPU build of torch is enough
python -m pytest -q tests                # core library tests
```

## Audit a tokenizer

```
python -m tokcount spectrum --tiktoken cl100k_base
python -m tokcount spectrum --hf openai-community/gpt2 --top 20
python -m tokcount spectrum --merges merges.txt
```

The command reports the number of spectrum entries and prints the largest
moduli first (30 entries by default). Each modulus gives the run-length residue
available to a star-free token readout under ordered merge passes. In cl100k_base
(GPT-4's table), spaces have modulus 128, and among the printable ASCII characters
`#`, `%`, `*`, `-`, `.`, `/`, `=` and `_` have modulus 64.

## Library

```python
from tokcount.bpe import BPE, BPEStream
from tokcount.spectrum import productive_spectrum, synthesize_spectrum
from tokcount.transducer import minimal
from tokcount.monoid import generate, maximal_subgroups

bpe = BPE.from_merges("ab", [("a", "a"), ("aa", "aa")])
print(bpe.encode("a" * 13))           # ['aaaa', 'aaaa', 'aaaa', 'a']
print(productive_spectrum(bpe))       # {'a': 4}
m = minimal(BPEStream(bpe))           # minimal subsequential transducer
groups = maximal_subgroups(generate(m.trans, m.n))
print(sorted({g.name for g in groups if g.order > 1}))   # ['Z4']

schedule = synthesize_spectrum("ab", {"a": 4, "ab": 8})
print(productive_spectrum(schedule))  # {'a': 4, 'ab': 8}
```

Going the other way, `tokcount.language` reads off the spectrum a regular
language needs. The language below holds when every maximal `a`-run has length
divisible by four; states 0 to 3 count the current run and state 4 rejects.

```python
from tokcount.language import DFA, needed_spectrum, image_is_star_free

runs = DFA(("a", "b"), {"a": (1, 2, 3, 0, 4), "b": (0, 4, 4, 4, 4)}, 0, frozenset({0}), 5)
print(needed_spectrum(runs))                                   # {'a': 4}
print(image_is_star_free(synthesize_spectrum("ab", {"a": 4}), runs))   # True
print(image_is_star_free(synthesize_spectrum("ab", {"a": 2}), runs))   # False
```

| module | contents |
|---|---|
| `tokcount/bpe.py` | merge schedules, ordered passes, streaming cascade, priority-queue reference and prefix-code construction |
| `tokcount/maxmatch.py` | greedy longest match; the vocabulary that embeds any permutation group |
| `tokcount/transducer.py` | reachable part, onward normalisation, minimisation |
| `tokcount/monoid.py` | transition monoids, aperiodicity, maximal subgroups and their isomorphism types |
| `tokcount/spectrum.py` | spectrum by isolated target parsing (Algorithm 1) or periodic necklaces, kept (productive) pairs, synthesis from prescribed moduli |
| `tokcount/production.py` | loaders for tiktoken and Hugging Face tokenizers, measured and predicted moduli |
| `tokcount/language.py` | automata for regular languages, the periods a language needs, preimages and images under a schedule |
| `tokcount/words.py` | primitive roots, Lyndon representatives, necklaces |

## Experiments

| script | paper | output | time (4 cores) |
|---|---|---|---|
| `experiments/e1_exhaustive.py` | machine checks of the structure theorems | `data/e1_summary.json`, `data/e1a_by_k.csv`, `data/e1d_groups.csv` | ~15 min |
| `experiments/e1e_languages.py` | languages through schedules: the needed spectrum against star-free token images | `data/e1e_languages.json`, `data/e1e_languages.csv` | ~10 s |
| `experiments/e1f_moduli.py` | moduli of the two letters over all schedules of E1a (Figure 2) | `data/e1f_moduli.csv` | ~10 s |
| `experiments/e2_production.py` | fifteen production tokenizers | `data/e2_production.csv` | ~40 min |
| `experiments/e2b_semantics.py` | pass semantics vs. official tiktoken | `data/e2b_semantics.json` | ~10 min |
| `experiments/e2c_monotone.py` | forward references in the eight pair-rank merge lists | `data/e2_monotone.json` | |
| `experiments/check_production_spectra.py` | independent spectrum comparison on twelve pinned BPE tables | checks `data/production_spectra.csv` | |
| `experiments/e3_probe.py` | probes of GPT-2 and Pythia-160m | `data/e3_probe.csv`, `data/e3_moduli.csv` | ~60 min |
| `experiments/e4_train.py` | training small transformers | `data/e4_train.csv` | ~60 min |
| `figures/make_figures.py` | all figures, tables and quoted numbers | `figures/out/` | seconds |

The five main experiment drivers (E1, E1e, E2, E3, E4) accept `--quick` for a smoke test. All randomness is seeded with
`tokcount.DEFAULT_SEED`.

## Figures

`figures/make_figures.py` reads only `data/` and writes into `figures/out/`:
pgfplots and TikZ sources for the data figures (`fig_*.tex`), LaTeX tables
(`tab_*.tex`), and `numbers.tex`, which holds every number quoted in the paper
as a macro. The paper and the supplement typeset these sources directly, so the
figures use the fonts of the text. `figures/figstyle.tex` fixes the colours (a dark
ink and greys plus two accents, blue `#2166AC` and vermilion `#C2562F`: in Figure 1 they separate what an
ordered merge schedule counts from what other segmenters count, in Figure 3 powers of
two from other periods, whatever their source),
the panel titles and the shared `aquila` axis style. Figure 3 places every measured
pattern of every tokenizer on a log2 period axis, so the powers of two (blue discs) sit on
the grey lattice lines, other periods are vermilion diamonds and period 1 is an open ring. `figures/preview.tex` typesets all of them, one per page:

```
python figures/make_figures.py
cd figures && pdflatex preview.tex      # figures/preview.pdf
```

## Data files

* `e2_production.csv`: tokenizer, algorithm, pattern (Python repr), measured period,
  predicted period, source of the prediction, agreement flag.
* `production_spectra.csv` records a separate static check. Its SHA-256 values
  identify the four public tiktoken rank files and eight Hugging Face tokenizer
  files. The latter also have repository revisions. From `code/`, run
  `python experiments/check_production_spectra.py` to compare the complete
  spectra and check Pythia's space period with and without preprocessing.
  To use local copies, pass `--input-dir DIR` with files named after the
  tokenizer column (`.tiktoken` for rank files, `.json` for Hugging Face).
* `e1e_languages.csv`: one row per schedule and language: which part of the
  experiment, how the schedule was chosen, its spectrum, the needed spectrum of
  the language (or `infinite`), the two criteria and whether they agree.
* `e1f_moduli.csv`: number of steps k, log2 of the moduli of a and of b, and the
  number of schedules with that combination.
* `e3_probe.csv`: model, pattern, layer, modulus m, probe accuracy, accuracy of a
  probe that reads only the last eight token identities, prediction gcd(m, M)/m, M.
* `e4_train.csv`: task, tokenizer, seed, modulus, in-distribution and extrapolation
  accuracy, prediction.

External inputs are public: the `tiktoken` vocabularies and the `tokenizer.json`
files and weights of the Hugging Face repositories listed in `tokcount/production.py`
and `experiments/e3_probe.py`.
