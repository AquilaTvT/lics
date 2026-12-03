"""Unit tests for the core library.  Run with:  python -m pytest -q code/tests"""
import random
from itertools import product

import pytest

from tokcount import DEFAULT_SEED
from tokcount.bpe import BPE, BPEStream, Step, binary_priority_code
from tokcount.maxmatch import MaxMatch, block_action, permutation_vocabulary
from tokcount.monoid import generate, is_aperiodic, nontrivial_groups
from tokcount.spectrum import (bpe_spectrum, chain_index, predicted_run_modulus,
                               productive_normal_form, productive_spectrum, steady_state, synthesize_spectrum)
from tokcount.transducer import minimal, run
from tokcount.words import canonical_pattern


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


def test_realise_every_small_binary_spectrum():
    patterns = ("a", "b", "ab", "aab", "abb")
    for moduli in product((1, 2, 4), repeat=len(patterns)):
        profile = dict(zip(patterns, moduli))
        schedule = synthesize_spectrum("ab", profile)
        active = {p: m for p, m in profile.items() if m > 1}
        assert productive_spectrum(schedule) == bpe_spectrum(schedule) == active
        available = set("ab")
        for step in schedule.steps:
            (x, y), = step.pairs
            assert x in available and y in available and step.target not in available
            available.add(step.target)
        self_passes = sum(step.is_self_merge for step in schedule.steps)
        assert self_passes == sum(m.bit_length() - 1 for m in active.values())
        assert len(schedule.steps) - self_passes <= sum(len(p) - 1 for p in active)
        assert schedule.max_token_length == max([1] + [len(p) * m for p, m in active.items()])
        for token in available:
            assert schedule.encode_reference(token) == [token]


@pytest.mark.parametrize("profile", [{"aa": 2}, {"ba": 2}, {"c": 2}, {"": 2},
                                     {"ab": 3}, {"ab": 0}, {"ab": True}])
def test_synthesis_rejects_invalid_profiles(profile):
    with pytest.raises(ValueError):
        synthesize_spectrum("ab", profile)


def test_productive_pairs_recover_outputs_and_spectrum():
    rng = random.Random(DEFAULT_SEED + 6)
    words = ["".join(w) for size in range(7) for w in product("ab", repeat=size)]
    for _ in range(80):
        vocab, steps = ["a", "b"], []
        for _ in range(12):
            target = rng.choice(vocab) + rng.choice(vocab)
            if len(target) > 12:
                continue
            splits = [(target[:i], target[i:]) for i in range(1, len(target))
                      if target[:i] in vocab and target[i:] in vocab]
            steps.append(Step(target, frozenset(rng.sample(splits, rng.randint(1, len(splits))))))
            if target not in vocab:
                vocab.append(target)
        original = BPE(("a", "b"), steps)
        normal = productive_normal_form(original)
        assert len(normal.steps) == len(normal.vocab) - 2
        assert all(original.encode(w) == normal.encode_reference(w) for w in words + vocab)
        profile = {}
        for step in normal.steps:
            (x, y), = step.pairs
            assert original.encode(step.target) == [step.target]
            if x == y:
                pattern, _ = canonical_pattern(x)
                profile[pattern] = 2 * profile.get(pattern, 1)
        assert profile == bpe_spectrum(original) == productive_spectrum(original)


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
                prefixed = tokenizer.encode("xxxxx" + word + "x" * padding)
                assert (prefixed[-1] in code) == ((successor + padding) % 5 == 0)


def test_greedy_readout_at_a_code_boundary():
    code = {"a", "ba", "bba", "bbb"}
    tokenizer = MaxMatch(code | {"b#", "bb#"}, "ab#")
    marked = code | {"#", "b#", "bb#"}
    encoding, merges = binary_priority_code(marked)
    priority = BPE.from_merges("01", merges)

    def encode_letters(word):
        return "".join(encoding[a] for a in word)

    for size in range(9):
        for letters in product("ab", repeat=size):
            word = "".join(letters)
            # This complete prefix code returns to its root on a or every third b.
            trailing_b = len(word) - len(word.rstrip("b"))
            assert (tokenizer.encode(word + "#")[-1] == "#") == (trailing_b % 3 == 0)
            coded = encode_letters(word + "#")
            tokens = priority.encode_reference(coded)
            assert tokens == [encode_letters(t) for t in tokenizer.encode(word + "#")]
            assert (tokens[-1] == encoding["#"]) == (trailing_b % 3 == 0)
    # On this same rule list a single sweep runs the extension rules too early.
    assert priority.encode(encoding["#"]) != [encoding["#"]]
    assert all(left != right for left, right in merges)
    available, missing = set(priority.alphabet), []
    for left, right in merges:
        missing.extend(token for token in (left, right) if token not in available)
        available.add(left + right)
    assert missing == ["01"]
    restored = BPE.from_merges("01", merges[-1:] + merges[:-1])
    assert productive_spectrum(restored) == {}


def test_priority_list_run_is_a_left_to_right_tree_scan():
    """The priority-queue run of the encoded code equals a one-pass scan on every binary input."""
    code = {"a", "ba", "bba", "bbb", "#", "b#", "bb#"}
    _, merges = binary_priority_code(code)
    priority = BPE.from_merges("01", merges)
    tree = {left + right for left, right in merges}

    def scan(bits):
        out, i = [], 0
        while i < len(bits):
            if bits.startswith("01", i):
                token, i = "01", i + 2
                while i < len(bits) and token + bits[i] in tree:
                    token, i = token + bits[i], i + 1
                out.append(token)
            else:
                out.append(bits[i])
                i += 1
        return out

    for size in range(14):
        for bits in product("01", repeat=size):
            word = "".join(bits)
            assert priority.encode_reference(word) == scan(word)
