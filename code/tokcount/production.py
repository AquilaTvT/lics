"""Production tokenizers: loading, measured run-length moduli, and predictions.

Measured modulus.  For a pattern rho we tokenize  'x' + rho*n + 'x'  for n in a
window [n0, n0 + span) far beyond every token length, compress the periodic core
of each token sequence (the repeated steady-state token block, see
``core_signature``) and return the least p such that the compressed sequences
for n and n + p coincide throughout the window.  This p is the number the
tokenizer "knows" about n: its output determines n mod p and nothing finer.

Predicted modulus.  Computed from the tokenizer's static description only:
* BPE (pair-rank or token-rank): the 2-adic spectrum of the merge list
  (tokcount.spectrum), after locating how the pre-tokenizer cuts a long run;
* bounded regex chunkers such as \\p{N}{1,3}: the chunk period;
* added-token (greedy longest-match) layers and WordPiece: the length of the
  longest matching token in the steady state;
* Unigram: the piece rho^k of least cost per character.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from math import gcd
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .bpe import BPE
from .words import canonical_pattern, primitive_root


# ------------------------------------------------------------------ signatures
def core_signature(toks: Sequence, max_period: int = 16, min_reps: int = 3):
    """Replace the longest periodic stretch (period <= max_period tokens, >= min_reps
    repetitions) by one copy of its period; keep everything else verbatim.

    Among all periods the stretch covering the most tokens wins (ties: smaller
    period), so that a short repetition inside one copy of the pattern is never
    mistaken for the steady state of the whole run."""
    n, best = len(toks), None
    for p in range(1, max_period + 1):
        i = 0
        while i + p < n:
            if toks[i] == toks[i + p]:
                j = i
                while j + p < n and toks[j] == toks[j + p]:
                    j += 1
                length = j + p - i
                if length >= min_reps * p and (best is None or length > best[2] - best[1]):
                    best = (p, i, j + p)
                i = j + 1
            else:
                i += 1
    if best is None:
        return ("raw", tuple(toks))
    p, s, e = best
    return (tuple(toks[:s]), tuple(toks[s:s + p]), tuple(toks[e:]))


def measured_modulus(encode: Callable[[str], Sequence], rho: str, n0: int = 1300,
                     span: int = 700, left: str = "x", right: str = "x") -> Optional[int]:
    sigs = [core_signature(encode(left + rho * n + right)) for n in range(n0, n0 + span)]
    for p in range(1, span // 2):
        if all(sigs[i] == sigs[i + p] for i in range(len(sigs) - p)):
            return p
    return None


# --------------------------------------------------------------- byte mapping
@lru_cache(maxsize=1)
def gpt2_byte_map() -> Dict[int, str]:
    """The reversible byte -> printable character map used by byte-level BPE."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + \
        list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    k = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + k)
            k += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


# ------------------------------------------------------------ tiktoken models
TIKTOKEN = ["r50k_base", "p50k_base", "cl100k_base", "o200k_base"]


def tiktoken_schedule(name: str) -> Tuple[BPE, Callable[[str], List[int]], object]:
    import tiktoken
    enc = tiktoken.get_encoding(name)
    ranks = enc._mergeable_ranks
    ordered = sorted(ranks, key=ranks.get)
    # bytes -> latin-1 strings so that every byte is one character
    toks = [b.decode("latin-1") for b in ordered]
    alphabet = [chr(i) for i in range(256)]
    bpe = BPE.from_token_ranks(alphabet, toks)
    return bpe, enc.encode_ordinary, enc


# ----------------------------------------------------------------- HF models
HF_REPOS = {
    "gpt2": "openai-community/gpt2",
    "pythia": "EleutherAI/pythia-160m",
    "phi2": "microsoft/phi-2",
    "qwen2.5": "Qwen/Qwen2.5-0.5B",
    "olmo2": "allenai/OLMo-2-0425-1B",
    "smollm2": "HuggingFaceTB/SmolLM2-135M",
    "mistral": "mistralai/Mistral-7B-v0.1",
    "llama2": "hf-internal-testing/llama-tokenizer",
    "bert": "google-bert/bert-base-uncased",
    "t5": "google-t5/t5-small",
    "xlmr": "FacebookAI/xlm-roberta-base",
}


@dataclass
class HFTokenizer:
    name: str
    cfg: dict
    tok: object                      # tokenizers.Tokenizer

    @property
    def model_type(self) -> str:
        m = self.cfg["model"]
        if "type" in m:
            return m["type"]
        if "merges" in m:
            return "BPE"
        if "unk_id" in m and isinstance(m.get("vocab"), list):
            return "Unigram"
        return "WordPiece"

    def encode(self, text: str) -> List[int]:
        return self.tok.encode(text, add_special_tokens=False).ids


def load_hf(name: str, lift_wordpiece_limit: bool = True) -> HFTokenizer:
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    path = hf_hub_download(HF_REPOS[name], "tokenizer.json")
    cfg = json.load(open(path, encoding="utf-8"))
    if lift_wordpiece_limit and cfg["model"].get("max_input_chars_per_word") is not None:
        # BERT maps words longer than 100 characters to [UNK]; lift the cap so that
        # the greedy algorithm itself is measured (reported in the paper).
        cfg["model"]["max_input_chars_per_word"] = 10 ** 7
    tok = Tokenizer.from_str(json.dumps(cfg))
    return HFTokenizer(name, cfg, tok)


def hf_bpe_schedule(h: HFTokenizer) -> BPE:
    m = h.cfg["model"]
    merges = []
    for item in m["merges"]:
        u, v = item.split(" ", 1) if isinstance(item, str) else item
        merges.append((u, v))
    alphabet = sorted({c for t in m["vocab"] for c in t})
    return BPE.from_merges(alphabet, merges)


# ------------------------------------------------------- pre-tokenizer probe
def long_chunk_of_run(split: Callable[[str], List[str]], rho: str, n: int = 600) -> Tuple[bool, int]:
    """Cut 'x' + rho^n + 'x' with the pre-tokenizer.  Returns (unbounded, period):
    unbounded=True when one chunk grows with n (BPE then sees the whole run);
    otherwise the chunks inside the run are bounded and repeat with `period`
    copies of rho."""
    a = split("x" + rho * n + "x")
    b = split("x" + rho * (n + 1) + "x")
    if max(len(c) for c in b) > max(len(c) for c in a):
        return True, 1
    # bounded chunks: find the period in copies of rho of the chunk-length pattern
    lens = [len(c) for c in split(rho * (n))]
    for per in range(1, 50):
        # period in copies: the chunk boundaries repeat after `per` copies of rho
        L = per * len(rho)
        bounds, s = set(), 0
        for x in lens:
            s += x
            bounds.add(s)
        mid = [q for q in sorted(bounds) if n * len(rho) // 4 < q < 3 * n * len(rho) // 4]
        if mid and all((q + L) in bounds for q in mid[:-5]):
            return False, per
    return False, 0


def predict_bpe_run(bpe: BPE, spec_cache: Dict[str, int], rho_mapped: str) -> int:
    """2-adic prediction for a pattern already written in the model's alphabet."""
    from .spectrum import steady_state
    root = primitive_root(rho_mapped)
    k = len(rho_mapped) // len(root)
    lyn, _ = canonical_pattern(root)
    if lyn not in spec_cache:
        _, e, live = steady_state(bpe, lyn)
        spec_cache[lyn] = e if live else 1
    M = spec_cache[lyn]
    return M // gcd(M, k)


def greedy_run_modulus(vocab: set, rho: str, prefix: str = "") -> int:
    """Steady-state period (in copies of rho) of greedy longest match on a long run."""
    from .maxmatch import MaxMatch
    alphabet = sorted(set(rho) | {c for t in vocab for c in t})
    mm = MaxMatch({prefix + t if False else t for t in vocab}, alphabet)
    toks = mm.encode(rho * 400)
    mid = toks[len(toks) // 4: 3 * len(toks) // 4]
    for d in range(1, len(mid)):
        if all(mid[i] == mid[i + d] for i in range(len(mid) - d)):
            return len("".join(mid[:d])) // len(rho)
    return 0


def unigram_run_modulus(pieces: Dict[str, float], rho: str) -> int:
    """Least-cost-per-copy power of rho among the Unigram pieces (cost = -log p)."""
    best = None
    for k in range(1, 200):
        s = rho * k
        if s in pieces:
            rate = -pieces[s] / k
            if best is None or rate < best[0] - 1e-12:
                best = (rate, k)
    return best[1] if best else 1
