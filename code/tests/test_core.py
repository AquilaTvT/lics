"""Unit tests for the core library.  Run with:  python -m pytest -q code/tests"""
import random

import pytest

from tokcount import DEFAULT_SEED
from tokcount.bpe import BPE, BPEStream
from tokcount.maxmatch import MaxMatch, block_action, permutation_vocabulary
from tokcount.monoid import generate, is_aperiodic, nontrivial_groups
from tokcount.spectrum import bpe_spectrum, chain_index, predicted_run_modulus, steady_state
from tokcount.transducer import minimal, run


def random_schedule(rng, alphabet="ab", k=6, p_self=0.35, max_len=10):
    vocab, merges = list(alphabet), []
    for _ in range(200):
        if len(merges) == k:
            break
        u = rng.choice(vocab)
        v = u if rng.random() < p_self else rng.choice(vocab)
        if (u, v) in merges or u + v in vocab or len(u + v) > max_len:
            continue
        merges.append((u, v))
        vocab.append(u + v)
    return merges


def test_pass_semantics_matches_priority_queue():
    rng = random.Random(DEFAULT_SEED)
    for _ in range(400):
        bpe = BPE.from_merges("ab", random_schedule(rng, k=rng.randint(1, 8)))
        for _ in range(10):
            w = "".join(rng.choice("ab") for _ in range(rng.randint(0, 30)))
            assert bpe.encode(w) == bpe.encode_reference(w)


def test_token_rank_semantics_matches_priority_queue():
    rng = random.Random(DEFAULT_SEED + 1)
    for _ in range(300):
        merges = random_schedule(rng, alphabet="abc", k=rng.randint(1, 8))
        tokens = [u + v for (u, v) in merges]
        bpe = BPE.from_token_ranks("abc", tokens)
        for _ in range(10):
            w = "".join(rng.choice("abc") for _ in range(rng.randint(0, 25)))
            assert bpe.encode(w) == bpe.encode_reference(w)


def test_stream_and_minimal_transducer_compute_the_tokenizer():
    rng = random.Random(DEFAULT_SEED + 2)
    for _ in range(60):
        bpe = BPE.from_merges("ab", random_schedule(rng, k=rng.randint(1, 6)))
        m = minimal(BPEStream(bpe))
        for _ in range(20):
            w = "".join(rng.choice("ab") for _ in range(rng.randint(0, 20)))
            assert list(run(m, w)) == bpe.encode(w)


def test_unary_doubling_chain():
    merges = [("a", "a"), ("aa", "aa"), ("aaaa", "aaaa")]
    bpe = BPE.from_merges("ab", merges)
    assert bpe_spectrum(bpe) == {"a": 8}
    m = minimal(BPEStream(bpe))
    groups = nontrivial_groups(generate(m.trans, m.n))
    assert max(g.order for g in groups) == 8 and all(g.cyclic for g in groups)


def test_shifted_phase_kills_the_self_merge():
    # (b,a) before (a,b): runs of "ab" never form, so (ab,ab) is dead
    bpe = BPE.from_merges("ab", [("b", "a"), ("a", "b"), ("ab", "ab")])
    assert bpe_spectrum(bpe) == {}
    m = minimal(BPEStream(bpe))
    assert is_aperiodic(generate(m.trans, m.n))


def test_predicted_modulus_for_powers():
    spec = {"a": 16}
    assert predicted_run_modulus(spec, "a") == 16
    assert predicted_run_modulus(spec, "aa") == 8
    assert predicted_run_modulus(spec, "aaaaaa") == 8
    assert predicted_run_modulus(spec, "b") == 1


def test_maxmatch_stream_matches_batch():
    rng = random.Random(DEFAULT_SEED + 3)
    for _ in range(200):
        V = {"".join(rng.choice("ab") for _ in range(rng.randint(2, 4))) for _ in range(rng.randint(1, 6))}
        mm = MaxMatch(V, "ab")
        for _ in range(10):
            w = "".join(rng.choice("ab") for _ in range(rng.randint(0, 20)))
            s, out = mm.init, []
            for c in w:
                s, o = mm.step(s, c)
                out.extend(o)
            out.extend(mm.final(s))
            assert out == mm.encode(w)


def test_permutation_vocabulary_simulates_a5():
    gens = {"x": (2, 3, 1, 4, 5), "y": (2, 3, 4, 5, 1)}
    vocab, alphabet = permutation_vocabulary(5, gens, "pqrsu")
    mm = MaxMatch(vocab, alphabet)
    for g, sig in gens.items():
        for j in range(1, 6):
            s, _ = block_action(mm, "pqrsu"[5 - j:], g + "pqrsu")
            assert s == "pqrsu"[5 - sig[j - 1]:]


def test_chain_index():
    J = chain_index("ababab", "ab")
    assert J == {0: 0, 2: 1, 4: 2}


def test_aquila_spelling_schedule_is_counter_free():
    # merges that spell the word "aquila" never repeat a pattern, so nothing is counted
    bpe = BPE.from_merges("aquil", [("a", "q"), ("aq", "u"), ("aqu", "i"), ("aqui", "l"), ("aquil", "a")])
    assert bpe.encode("aquila") == ["aquila"]
    assert bpe_spectrum(bpe) == {}


def test_fast_paths_agree_with_reference():
    from tokcount.spectrum import candidate_patterns, steady_state, steady_state_fast
    rng = random.Random(DEFAULT_SEED + 4)
    for _ in range(300):
        merges = random_schedule(rng, alphabet="abc", k=rng.randint(1, 9), p_self=0.5)
        for bpe in (BPE.from_merges("abc", merges), BPE.from_token_ranks("abc", [u + v for (u, v) in merges])):
            for _ in range(5):
                w = "".join(rng.choice("abc") for _ in range(rng.randint(0, 25)))
                assert bpe.encode_fast(w) == bpe.encode(w)
            for rho in candidate_patterns(bpe) + ["ab", "abc"]:
                slow, fast = steady_state(bpe, rho), steady_state_fast(bpe, rho)
                assert (slow[1], slow[2]) == (fast[1], fast[2])


def test_worked_example_of_the_paper():
    merges = [("a", "b"), ("ab", "ab"), ("b", "b"), ("abab", "abab"), ("b", "a"), ("ba", "ba")]
    bpe = BPE.from_merges("ab", merges)
    assert bpe_spectrum(bpe) == {"ab": 4, "b": 2}
    assert bpe.encode("ab" * 11) == ["abababab", "abababab", "abab", "ab"]
    assert bpe.encode("ba" * 5) == ["b", "abababab", "a"]
    m = minimal(BPEStream(bpe))
    names = sorted({g.name for g in nontrivial_groups(generate(m.trans, m.n))})
    assert names == ["Z2", "Z4"]


def test_repeated_pair_after_alternative_derivation():
    # The first bab pass sees no ba in a bab run. The later b+ab pass
    # creates bab, making the second (bab,bab) pass live.
    merges = [("a", "b"), ("b", "a"), ("ba", "b"), ("bab", "bab"),
              ("b", "ab"), ("bab", "bab")]
    bpe = BPE.from_merges("ab", merges)
    assert bpe.encode_fast("babbab") == bpe.encode("babbab") == ["babbab"]
    assert bpe_spectrum(bpe) == {"abb": 2}


def test_order_24_group_names_require_a_faithful_action():
    from itertools import permutations, product

    symmetric = set(permutations(range(4)))
    assert nontrivial_groups(symmetric)[0].name == "S4"
    # SL(2,3) permutes the eight nonzero vectors. Its order-three subgroups
    # have a nontrivial conjugation kernel, despite its eight elements of order 3.
    points = [p for p in product(range(3), repeat=2) if p != (0, 0)]
    binary_tetrahedral = {
        tuple(points.index(((a*x + b*y) % 3, (c*x + d*y) % 3)) for x, y in points)
        for a, b, c, d in product(range(3), repeat=4) if (a*d - b*c) % 3 == 1
    }
    group, = nontrivial_groups(binary_tetrahedral)
    assert (group.order, group.abelian, group.name) == (24, False, "nonabelian(24)")


def test_large_noncyclic_abelian_group():
    # Independent rotations of two 17-cycles.
    perms = {tuple((i + a) % 17 for i in range(17)) +
             tuple(17 + (i + b) % 17 for i in range(17))
             for a in range(17) for b in range(17)}
    group, = nontrivial_groups(perms)
    assert (group.order, group.abelian, group.cyclic) == (289, True, False)

def test_binary_prefix_code_generator_blocks():
    # Schützenberger's binary code, as given in Pin (1978), Corollary 1.3.
    code = {"xxxxx", "xy", "yxxxx", "xxyxxx", "xxxyxx", "xxxxyx"}
    tokenizer = MaxMatch(code, "xy")
    for state in range(5):
        for block, successor in [("x", (state + 1) % 5),
                                 ("yxxxxx", (1, 0, 2, 3, 4)[state])]:
            word = "x" * state + block
            # Appending exactly the right number of x's returns to a boundary.
            for padding in range(5):
                tokens = tokenizer.encode(word + "x" * padding)
                assert all(t in code for t in tokens) == ((successor + padding) % 5 == 0)
