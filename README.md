# What Tokenizers Count: The Spectrum of Byte-Pair Encoding

Formal-language results on transformers are stated over tokens, but language models read
text through a tokenizer, and a tokenizer can count. For byte-pair encoding by an ordered
merge schedule, a finite spectrum of primitive patterns and power-of-two moduli determines
exactly what a star-free test on the tokens can define: first-order logic with predicates
that count consecutive copies of a pattern modulo its modulus, all of it in AC⁰. The
spectrum also determines every nontrivial maximal subgroup of the transition monoid of the
minimal transducer (one cyclic group per rotation of each pattern), decides inclusion
between the classes of two schedules by pointwise divisibility, and can be realised with
the fewest possible self-merges and the smallest possible largest token. A recogniser that
already counts gains nothing from a schedule. A regular language is definable through a
schedule exactly when the period of each primitive word in its syntactic monoid divides
that word's modulus, so each such language has a least spectrum; for a language given by a
deterministic automaton, deciding this for a given schedule or for some schedule is
PSPACE-complete. Beyond ordered schedules, a test on the last token can define an
NC¹-complete language: under greedy longest match with eight tokens, under minimum-cost
(Unigram) segmentation with thirteen, and under a merge list with a single rule out of
order. On fifteen production tokenizers, all 1,070 nontrivial periods that the spectrum
predicts are measured exactly; through GPT-4's tokenizer a star-free test reads the length
of a run of spaces modulo 128.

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
