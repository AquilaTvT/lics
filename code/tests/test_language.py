"""Languages read through a schedule: the needed spectrum against star-free token images."""
import random

from tokcount import DEFAULT_SEED
from tokcount.bpe import BPE, BPEStream
from tokcount.language import (canonical_by_bigrams, DFA, divides_spectrum, equivalent,
                               image_automaton, image_is_star_free, minimize, needed_spectrum,
                               preimage, restrict)
from tokcount.spectrum import productive_spectrum, synthesize_spectrum
from tokcount.transducer import minimal


def runs_divisible_by_four():
    """Every maximal a-run has length divisible by four (states 0-3 count, 4 rejects)."""
    return DFA(("a", "b"), {"a": (1, 2, 3, 0, 4), "b": (0, 4, 4, 4, 4)}, 0, frozenset({0}), 5)


def even_number_of_as():
    return DFA(("a", "b"), {"a": (1, 0), "b": (0, 1)}, 0, frozenset({0}), 2)


def ab_copies_divisible_by_eight():
    """(ab)^n with 8 | n; state 16 rejects."""
    a = tuple((i + 1) % 16 if i % 2 == 0 else 16 for i in range(16)) + (16,)
    b = tuple((i + 1) % 16 if i % 2 == 1 else 16 for i in range(16)) + (16,)
    return DFA(("a", "b"), {"a": a, "b": b}, 0, frozenset({0}), 17)


def random_merges(rng, k):
    vocab, merges = ["a", "b"], []
    for _ in range(200):
        if len(merges) == k:
            break
        u = rng.choice(vocab)
        v = u if rng.random() < 0.4 else rng.choice(vocab)
        if u + v not in vocab:
            merges.append((u, v))
            vocab.append(u + v)
    return merges


def test_needed_spectrum_examples():
    assert needed_spectrum(runs_divisible_by_four()) == {"a": 4}
    assert needed_spectrum(even_number_of_as()) is None
    assert needed_spectrum(ab_copies_divisible_by_eight()) == {"ab": 8}


def test_least_schedule_and_its_neighbours():
    L = runs_divisible_by_four()
    for spectrum, expected in [({"a": 4}, True), ({"a": 8, "b": 2}, True), ({"a": 2}, False), ({}, False)]:
        S = synthesize_spectrum("ab", spectrum)
        assert divides_spectrum(needed_spectrum(L), productive_spectrum(S)) == expected
        assert image_is_star_free(S, L) == expected


def test_counting_across_runs_is_never_exposed():
    L = even_number_of_as()
    for spectrum in [{}, {"a": 2}, {"a": 4, "ab": 2, "b": 8}]:
        assert image_is_star_free(synthesize_spectrum("ab", spectrum), L) is False


def test_image_is_the_bigram_local_language():
    rng = random.Random(DEFAULT_SEED + 31)
    for _ in range(60):
        bpe = BPE.from_merges("ab", random_merges(rng, rng.randint(1, 6)))
        img, tokens = image_automaton(minimal(BPEStream(bpe)), list(bpe.alphabet))
        assert equivalent(minimize(img), minimize(restrict(canonical_by_bigrams(bpe), tokens)))


def test_preimages_need_a_divisor_of_their_schedule():
    rng = random.Random(DEFAULT_SEED + 32)
    for _ in range(40):
        T = BPE.from_merges("ab", random_merges(rng, rng.randint(1, 5)))
        vocab = T.vocab
        last = rng.choice(vocab)
        K = DFA(tuple(vocab), {t: (1 if t == last else 0,) * 2 for t in vocab}, 0, frozenset({1}), 2)
        L = preimage(T, K)
        need = needed_spectrum(L)
        assert need is not None and divides_spectrum(need, productive_spectrum(T))
        assert image_is_star_free(synthesize_spectrum("ab", need), L)


def _transformation(dfa, word):
    t = tuple(range(dfa.n))
    for a in word:
        t = tuple(dfa.delta[a][q] for q in t)
    return t


def _has_long_cycle(t):
    """True iff the transformation has a cycle of length at least two (it is not aperiodic)."""
    for s in range(len(t)):
        seen, q = [], s
        while q not in seen:
            seen.append(q)
            q = t[q]
        if len(seen) - seen.index(q) >= 2:
            return True
    return False


def _two_word_witness(dfa, max_len):
    """Words with the same non-aperiodic image that differ before either ends."""
    by_image = {}
    for length in range(1, max_len + 1):
        for k in range(2 ** length):
            w = tuple("ab"[(k >> i) & 1] for i in range(length))
            t = _transformation(dfa, w)
            if _has_long_cycle(t):
                for v in by_image.get(t, ()):
                    m = min(len(v), len(w))
                    if v[:m] != w[:m]:
                        return v, w
                by_image.setdefault(t, []).append(w)
    return None


def test_infinite_support_has_a_two_word_witness():
    # the criterion behind the PSPACE upper bound: m_L is nontrivial on infinitely many
    # necklaces iff two words with one non-aperiodic image differ before either ends
    rng = random.Random(DEFAULT_SEED)
    infinite = 0
    for _ in range(150):
        n = rng.randint(2, 4)
        delta = {a: tuple(rng.randrange(n) for _ in range(n)) for a in "ab"}
        acc = frozenset(q for q in range(n) if rng.random() < 0.5) or frozenset({0})
        dfa = minimize(DFA(("a", "b"), delta, 0, acc, n))
        witness = _two_word_witness(dfa, 6)
        if needed_spectrum(dfa) is None:
            infinite += 1
            assert witness is not None
        else:
            assert witness is None
    assert infinite > 0
