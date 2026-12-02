"""Command line: audit the counters of a BPE merge list.

    python -m tokcount spectrum --tiktoken cl100k_base
    python -m tokcount spectrum --hf openai-community/gpt2 --top 20
    python -m tokcount spectrum --merges path/to/merges.txt

The spectrum lists every pattern whose runs the merge list keeps halving, with the
modulus 2^j up to which the token sequence reveals the run length.  It looks at the
merge list only; pre-tokenizer rules (for example digit chunking) and added tokens
can cut runs before BPE sees them, see experiments/e2_production.py.
"""

import argparse
import sys

from . import DEFAULT_SEED, _AQUILA, __version__
from .bpe import BPE
from .spectrum import productive_spectrum


def _show(c: str) -> str:
    return repr(c)[1:-1] if c.isprintable() and c != " " else repr(c)


def _load(args) -> BPE:
    if args.tiktoken:
        from .production import tiktoken_schedule
        return tiktoken_schedule(args.tiktoken)[0]
    if args.hf:
        from .production import HF_REPOS, hf_bpe_schedule, load_hf
        if args.hf not in HF_REPOS:
            HF_REPOS[args.hf] = args.hf
        return hf_bpe_schedule(load_hf(args.hf))
    merges = []
    with open(args.merges, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#version") or not line.strip():
                continue
            u, v = line.rstrip("\n").split(" ", 1)
            merges.append((u, v))
    alphabet = sorted({c for (u, v) in merges for c in u + v})
    return BPE.from_merges(alphabet, merges)


def _aquila() -> None:
    # A schedule that spells the name and then doubles it: one live pattern, modulus 4.
    merges = [("a", "q"), ("aq", "u"), ("aqu", "i"), ("aqui", "l"), ("aquil", "a"),
              ("aquila", "aquila"), ("aquilaaquila", "aquilaaquila")]
    bpe = BPE.from_merges("aquil", merges)
    print("aquila: %d merges, spectrum %s (patterns are stored as their least rotation)"
          % (len(merges), productive_spectrum(bpe)))
    print("        default seed %d = %s" % (DEFAULT_SEED, "+".join(str(ord(c)) for c in _AQUILA)))
    print("        'aquila'*7 ->", bpe.encode("aquila" * 7))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tokcount", description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", action="version", version="tokcount " + __version__)
    ap.add_argument("--aquila", action="store_true", help=argparse.SUPPRESS)
    sub = ap.add_subparsers(dest="cmd")
    sp = sub.add_parser("spectrum", help="2-adic spectrum of a BPE merge list")
    g = sp.add_mutually_exclusive_group(required=True)
    g.add_argument("--tiktoken", help="name of a tiktoken encoding, e.g. cl100k_base")
    g.add_argument("--hf", help="Hugging Face repository with a BPE tokenizer.json")
    g.add_argument("--merges", help="plain merges.txt file (one 'u v' pair per line)")
    sp.add_argument("--top", type=int, default=30, help="how many patterns to print")
    args = ap.parse_args(argv)
    if args.aquila:
        _aquila()
        return 0
    if args.cmd != "spectrum":
        ap.print_help()
        return 1
    bpe = _load(args)
    spec = productive_spectrum(bpe)
    print("steps: %d   live patterns: %d" % (len(bpe.steps), len(spec)))
    for rho, M in sorted(spec.items(), key=lambda kv: (-kv[1], kv[0]))[: args.top]:
        print("  %-24s modulus %d" % (_show(rho), M))
    return 0


if __name__ == "__main__":
    sys.exit(main())
