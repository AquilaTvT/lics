"""E2c: is each Hugging Face merge list a merge schedule?

A merge list is a schedule in the sense of the paper when every merge uses only
tokens created by earlier merges (or single symbols).  For each BPE tokenizer of E2
we count the merges that violate this.  Output: data/e2_monotone.json
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tokcount.production import hf_bpe_schedule, load_hf  # noqa: E402

NAMES = ["gpt2", "pythia", "phi2", "qwen2.5", "olmo2", "smollm2", "mistral", "llama2"]
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "e2_monotone.json")


def main():
    res = {}
    for name in NAMES:
        bpe = hf_bpe_schedule(load_hf(name))
        created = {}
        for i, st in enumerate(bpe.steps):
            created.setdefault(st.target, i)
        bad = 0
        for i, st in enumerate(bpe.steps):
            u, v = next(iter(st.pairs))
            if (len(u) > 1 and created.get(u, -1) > i) or (len(v) > 1 and created.get(v, -1) > i):
                bad += 1
        res[name] = dict(merges=len(bpe.steps), nonmonotone=bad)
        print(name, res[name], flush=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
