"""Compare the two static spectrum algorithms on the pinned production BPE tables."""

import argparse
import base64
import csv
import hashlib
import json
import sys
from pathlib import Path
from urllib.request import urlopen

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from tokcount.bpe import BPE
from tokcount.production import HF_REPOS, TIKTOKEN, HFTokenizer, hf_bpe_schedule, measured_modulus
from tokcount.spectrum import bpe_spectrum, productive_normal_form, productive_spectrum


def load_table(row, input_dir):
    name = row["tokenizer"]
    if name in TIKTOKEN:
        filename = f"{name}.tiktoken"
        url = f"https://openaipublic.blob.core.windows.net/encodings/{filename}"
    else:
        filename = f"{name}.json"
        url = f"https://huggingface.co/{HF_REPOS[name]}/resolve/{row['revision']}/tokenizer.json"
    if input_dir:
        data = (input_dir / filename).read_bytes()
    else:
        with urlopen(url, timeout=90) as source:
            data = source.read()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"{name}: vocabulary file digest differs from the recorded input")
    if name in TIKTOKEN:
        ranks = {base64.b64decode(token): int(rank)
                 for token, rank in (line.split() for line in data.splitlines())}
        tokens = [t.decode("latin-1") for t in sorted(ranks, key=ranks.get)]
        return BPE.from_token_ranks(map(chr, range(256)), tokens)
    if name == "pythia":
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_str(data.decode("utf-8"))
        measured = measured_modulus(lambda s: tokenizer.encode(s, add_special_tokens=False).ids, " ")
        if measured != 24:
            raise ValueError(f"Pythia: the full tokenizer gave space period {measured}, expected 24")
    return hf_bpe_schedule(HFTokenizer(name, json.loads(data), None))


def check(row, bpe):
    name = row["tokenizer"]
    periodic = bpe_spectrum(bpe)
    isolated = productive_spectrum(bpe)
    if isolated != periodic:
        raise ValueError(f"{name}: the spectrum algorithms disagree")
    seen = set(bpe.alphabet)
    forward = 0
    for step in bpe.steps:
        forward += any(u not in seen or v not in seen for u, v in step.pairs)
        seen.add(step.target)
    normal = productive_normal_form(bpe)
    observed = {"passes": len(bpe.steps), "forward_references": forward,
                "productive_passes": len(normal.steps),
                "productive_self_merges": sum(s.is_self_merge for s in normal.steps),
                "active_necklaces": len(isolated), "max_modulus": max(isolated.values(), default=1)}
    for field, value in observed.items():
        if value != int(row[field]):
            raise ValueError(f"{name}: {field} is {value}, expected {row[field]}")
    if name == "pythia" and isolated.get("\u0120") != 512:
        raise ValueError("Pythia: the byte-level space symbol should have modulus 512")
    print(f"{name}: both spectra agree on {len(isolated)} active necklaces")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path,
                        help="use local <tokenizer>.tiktoken or <tokenizer>.json files")
    args = parser.parse_args()
    with (CODE / "data" / "production_spectra.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    expected = set(TIKTOKEN) | (set(HF_REPOS) - {"bert", "t5", "xlmr"})
    if len(rows) != len(expected) or {r["tokenizer"] for r in rows} != expected:
        raise ValueError("The production BPE manifest requires each of the twelve tables once")
    for row in rows:
        check(row, load_table(row, args.input_dir))


if __name__ == "__main__":
    main()
