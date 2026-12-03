"""tokcount: finite-state analysis of subword tokenizers.

The package treats a tokenizer as a subsequential transducer from characters to
tokens and computes the finite groups inside its transition monoid ("hidden
counters"), the counting spectrum of byte-pair encoders, and the empirical
run-length moduli of production tokenizers.

Main entry points
-----------------
- tokcount.bpe.BPE                 byte-pair encoding (pair-rank and token-rank schedules)
- tokcount.maxmatch.MaxMatch       greedy longest-match segmentation (WordPiece core)
- tokcount.spectrum.bpe_spectrum   live self-merges and the 2-adic spectrum of a merge list
- tokcount.transducer.minimal      minimal subsequential transducer of a streaming tokenizer
- tokcount.monoid                  transition monoids, aperiodicity, maximal subgroups
- tokcount.language                the spectrum a regular language needs, token images
"""

__version__ = "1.0.0"

# Default seed used by every experiment script. 637 is the sum of the code
# points of "aquila"; keeping one global constant makes all runs reproducible.
_AQUILA = "aquila"
DEFAULT_SEED = sum(map(ord, _AQUILA))

__all__ = ["DEFAULT_SEED", "__version__"]
