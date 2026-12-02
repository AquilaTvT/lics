# tokcount — counters hidden in subword tokenizers

Code and data for the paper *What Tokenizers Count: The Spectrum of Byte-Pair Encoding*.

The BPE schedules and greedy vocabularies in the library define subsequential transducers. The finite
groups inside its transition monoid are modular counters that it computes for the
language model behind it. This package builds the minimal transducer of a tokenizer,
finds those groups, computes the counting spectrum of a byte-pair-encoding merge list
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

prints every pattern whose runs the merge list keeps halving, with the modulus 2^j up
to which the token sequence reveals the run length. Example (GPT-4's vocabulary):
space runs modulo 128, `#`, `-`, `=`, `_` and others modulo 64.

## Library

```python
from tokcount.bpe import BPE, BPEStream
from tokcount.spectrum import bpe_spectrum
from tokcount.transducer import minimal
from tokcount.monoid import generate, maximal_subgroups

bpe = BPE.from_merges("ab", [("a", "a"), ("aa", "aa")])
print(bpe.encode("a" * 13))           # ['aaaa', 'aaaa', 'aaaa', 'a']
print(bpe_spectrum(bpe))              # {'a': 4}
m = minimal(BPEStream(bpe))           # minimal subsequential transducer
groups = maximal_subgroups(generate(m.trans, m.n))
print(sorted({g.name for g in groups if g.order > 1}))   # ['Z4']
```

| module | contents |
|---|---|
| `tokcount/bpe.py` | merge schedules (pair rank, token rank), pass semantics, priority-queue reference, streaming cascade |
| `tokcount/maxmatch.py` | greedy longest match; the vocabulary that embeds any permutation group |
| `tokcount/transducer.py` | reachable part, onward normalisation, minimisation |
| `tokcount/monoid.py` | transition monoids, aperiodicity, maximal subgroups and their isomorphism types |
| `tokcount/spectrum.py` | steady states of runs, live self-merges, the spectrum (Algorithm 1 of the paper) |
| `tokcount/production.py` | loaders for tiktoken and Hugging Face tokenizers, measured and predicted moduli |
| `tokcount/words.py` | primitive roots, Lyndon representatives, necklaces |

## Experiments

| script | paper | output | time (4 cores) |
|---|---|---|---|
| `experiments/e1_exhaustive.py` | machine checks of the structure theorems | `data/e1_summary.json`, `data/e1a_by_k.csv`, `data/e1d_groups.csv` | ~15 min |
| `experiments/e2_production.py` | fifteen production tokenizers | `data/e2_production.csv` | ~40 min |
| `experiments/e2b_semantics.py` | pass semantics vs. official tiktoken | `data/e2b_semantics.json` | ~10 min |
| `experiments/e3_probe.py` | probes of GPT-2 and Pythia-160m | `data/e3_probe.csv`, `data/e3_moduli.csv` | ~60 min |
| `experiments/e4_train.py` | training small transformers | `data/e4_train.csv` | ~60 min |
| `figures/make_figures.py` | all figures, tables and quoted numbers | `figures/out/` | seconds |

The four main experiment drivers accept `--quick` for a smoke test. All randomness is seeded with
`tokcount.DEFAULT_SEED`. Figures are drawn only from the files in `data/`, and
`figures/out/numbers.tex` holds the numerical summary macros as a LaTeX macro.

## Data files

* `e2_production.csv`: tokenizer, algorithm, pattern (Python repr), measured modulus,
  predicted modulus, source of the prediction, agreement flag.
* `e3_probe.csv`: model, pattern, layer, modulus m, probe accuracy, accuracy of a
  probe that reads only the last eight token identities, prediction gcd(m, M)/m, M.
* `e4_train.csv`: task, tokenizer, seed, modulus, in-distribution and extrapolation
  accuracy, prediction.

External inputs are public: the `tiktoken` vocabularies and the `tokenizer.json`
files and weights of the Hugging Face repositories listed in `tokcount/production.py`
and `experiments/e3_probe.py`.
