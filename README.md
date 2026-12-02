# What the Tokenizer Counts — the group theory of subword segmentation

A language model reads text through a tokenizer, and the tokenizer is a finite-state
machine. The finite groups inside that machine are modular counters it computes for
the model. Byte-pair encoding can only count modulo powers of two, along runs of
short patterns, and its counters can be read off the merge list. Greedy longest
match (WordPiece) can hide any finite group.

| deliverable | file |
|---|---|
| paper (LIPIcs format, as required for LICS 2027) | `paper/main.pdf` (sources in `paper/`) |
| paper followed by the full appendix, single PDF for submission | `paper/submission.pdf` |
| supplementary material: full proofs, experiment details, full data table | `supplement/supplement.pdf` |
| research notes: from the question to the results (Chinese) | `docs/process.pdf` |
| step-by-step handbook for reproduction, submission and follow-up work (Chinese) | `docs/nextsteps.pdf` |
| code and data bundle (package, experiments, raw data, figures) | `release/tokcount-code-data.zip` |
| code | `code/` (see `code/README.md`) |

Build everything from the raw data:

```
make test       # unit tests
make data       # rerun the four experiments (2-3 h on 4 CPU cores)
make figures    # figures, tables and every quoted number, from code/data/
make pdf        # paper, supplement and the two notes
make release    # code + data bundle
```

All numbers in the PDFs come from `code/figures/out/numbers.tex`, which
`code/figures/make_figures.py` writes from the raw files in `code/data/`.
