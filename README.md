# What Tokenizers Count: The Spectrum of Byte-Pair Encoding

An ordered BPE schedule has a finite spectrum of primitive patterns and dyadic moduli.
It determines every nontrivial maximal subgroup of the transition monoid of the
minimal transducer and which character languages a star-free token readout
recognises. Pointwise divisibility of the moduli decides inclusion between the
language classes of two schedules. Every finite spectrum can also be realised by a
fresh-target pair-rank schedule. The construction attains the minimum number of
self-merges and the minimum possible maximum token length. A regular
language is definable through a given schedule exactly when the period of each primitive
word in its syntactic monoid divides that word's modulus, so each language that
some schedule exposes has a least spectrum; for a language given by a deterministic
automaton, deciding this for a given schedule or for some schedule is PSPACE-complete. Without the ordering, a last-token test can have
an NC¹-complete character preimage, under greedy longest match with eight tokens or
under a priority list without self-merges.

| deliverable | file in `deliverables/` (built from) |
|---|---|
| paper (LIPIcs format, as required for LICS 2027) | `What Tokenizers Count - The Spectrum of Byte-Pair Encoding.pdf` (`paper/main.pdf`) |
| paper followed by the full appendix, single PDF for submission | `What Tokenizers Count - The Spectrum of Byte-Pair Encoding (with Appendix).pdf` (`paper/submission.pdf`) |
| supplementary material: full proofs, experiment details, full data table | `What Tokenizers Count - The Spectrum of Byte-Pair Encoding (Supplementary Material).pdf` (`supplement/supplement.pdf`) |
| research notes: from the question to the results (Chinese) | `分词器在数什么 - 字节对编码的谱（研究问题、证明与实验记录）.pdf` (`docs/process.pdf`) |
| handbook for reproduction, submission and follow-up work (Chinese) | `分词器在数什么 - 字节对编码的谱（复现与投稿手册）.pdf` (`docs/nextsteps.pdf`) |
| code and data bundle (package, experiments, raw data, figures) | `What Tokenizers Count - The Spectrum of Byte-Pair Encoding (Code and Data).zip` (`release/tokcount-code-data.zip`) |
| code | `code/` (see `code/README.md`) |

Build everything from the raw data:

```
make test          # unit tests
make data          # rerun the experiments (about 3 h on 4 CPU cores)
make figures       # figure sources (TikZ/pgfplots), tables and every quoted number, from code/data/
make pdf           # paper, supplement and the two notes
make release       # code + data bundle
make deliverables  # final files under their titles, with checksums
```

The numerical summary macros in the PDFs come from `code/figures/out/numbers.tex`, which
`code/figures/make_figures.py` writes from the raw files in `code/data/`. The data
figures are pgfplots and TikZ sources written by the same script and typeset inside
the papers; Figure 1 is drawn directly in TikZ (`paper/figures/overview.tex`).
