"""E2b: pass semantics versus the official tiktoken encoder on real chunks.

For each tiktoken vocabulary we cut a text sample into pre-tokenizer chunks with the
encoding's own regular expression and compare, chunk by chunk, the token sequence
of our pass semantics (tokcount.bpe.BPE.encode_fast on the token-rank schedule) with
the official encoder.  The sample is the source code and documentation of this
standard-library modules argparse, csv, json and textwrap (fixed for a given Python
version) plus generated runs of every printable character.

Output: data/e2b_semantics.json
"""

import json
import os
import sys

import regex

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tokcount.production import TIKTOKEN, tiktoken_schedule  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "data", "e2b_semantics.json")


def sample_text():
    import argparse
    import csv
    import inspect
    import json as json_mod
    import textwrap
    parts = [inspect.getsource(m) for m in (argparse, csv, json_mod, textwrap)]
    runs = []
    for c in [chr(i) for i in range(32, 127)] + ["\n", "\t"]:
        for n in (2, 3, 5, 8, 13, 21, 34, 55, 89, 144):
            runs.append("x" + c * n + "x ")
    return "\n".join(parts) + "\n" + "".join(runs)


def main():
    text = sample_text()
    res = {}
    for name in TIKTOKEN:
        bpe, encode, enc = tiktoken_schedule(name)
        pat = regex.compile(enc._pat_str)
        chunks = [m.group(0) for m in pat.finditer(text)]
        uniq = sorted(set(chunks))
        bad = 0
        for ch in uniq:
            ours = bpe.encode_fast(ch.encode("utf-8").decode("latin-1"))
            theirs = [enc.decode_single_token_bytes(t).decode("latin-1") for t in enc.encode_ordinary(ch)]
            bad += int(ours != theirs)
        res[name] = dict(chunks=len(chunks), distinct_chunks=len(uniq), mismatches=bad)
        print(name, res[name], flush=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
