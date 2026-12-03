"""Regular languages read through a merge schedule.

For a regular language L and a primitive word u, ``m_L(u)`` is the period of the
image of u in the syntactic monoid of L.  The paper shows that L is first-order
definable through the tokenizer of a schedule S exactly when m_L(u) divides the
modulus M_S(u) for every primitive u, and exactly when the token language
tau_S(L) is star-free.  This module computes both sides independently:

* ``needed_spectrum`` reads m_L off the syntactic monoid (``None`` when m_L is
  nontrivial on infinitely many necklaces);
* ``image_is_star_free`` builds tau_S(L) from the minimal transducer of tau_S
  and tests its syntactic monoid for aperiodicity.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, FrozenSet, Hashable, Iterable, List, Optional, Sequence, Tuple

from .bpe import BPE, BPEStream
from .monoid import compose, generate, index_and_period, is_aperiodic
from .transducer import Minimal, minimal
from .words import lyndon_rotation, primitive_root


@dataclass
class DFA:
    """Complete deterministic automaton on states 0..n-1; delta[a][q] is the successor."""
    alphabet: Tuple[Hashable, ...]
    delta: Dict[Hashable, Tuple[int, ...]]
    start: int
    accept: FrozenSet[int]
    n: int

    def run(self, word: Iterable[Hashable], q: Optional[int] = None) -> int:
        q = self.start if q is None else q
        for a in word:
            q = self.delta[a][q]
        return q

    def accepts(self, word: Iterable[Hashable]) -> bool:
        return self.run(word) in self.accept


def minimize(d: DFA) -> DFA:
    """Reachable part followed by Moore partition refinement."""
    order, index = [d.start], {d.start: 0}
    queue = deque([d.start])
    while queue:
        q = queue.popleft()
        for a in d.alphabet:
            r = d.delta[a][q]
            if r not in index:
                index[r] = len(order)
                order.append(r)
                queue.append(r)
    cls = {q: int(q in d.accept) for q in order}
    count = len(set(cls.values()))
    while True:
        sig = {q: (cls[q],) + tuple(cls[d.delta[a][q]] for a in d.alphabet) for q in order}
        ids: Dict = {}
        new = {q: ids.setdefault(sig[q], len(ids)) for q in order}
        if len(ids) == count:
            cls = new
            break
        cls, count = new, len(ids)
    rep = {}
    for q in order:
        rep.setdefault(cls[q], q)
    delta = {a: tuple(cls[d.delta[a][rep[c]]] for c in range(count)) for a in d.alphabet}
    accept = frozenset(c for c in range(count) if rep[c] in d.accept)
    return DFA(tuple(d.alphabet), delta, cls[d.start], accept, count)


@dataclass
class Syntactic:
    """Syntactic monoid of a language, as the transition monoid of its minimal DFA."""
    dfa: DFA
    gens: Dict[Hashable, Tuple[int, ...]]
    words: Dict[Tuple[int, ...], Tuple]     # element -> a shortest word representing it

    @property
    def size(self) -> int:
        return len(self.words)

    def image(self, word: Iterable[Hashable]) -> Tuple[int, ...]:
        f = tuple(range(self.dfa.n))
        for a in word:
            f = compose(f, self.gens[a])
        return f

    def period(self, word: Iterable[Hashable]) -> int:
        return index_and_period(self.image(word))[1]


def syntactic_monoid(d: DFA, limit: int = 500000) -> Syntactic:
    m = minimize(d)
    gens = {a: m.delta[a] for a in m.alphabet}
    return Syntactic(m, gens, _tuple_words(gens, m.n, limit))


def _tuple_words(gens, n, limit):
    ident = tuple(range(n))
    words = {ident: ()}
    queue = deque([ident])
    letters = list(gens)
    while queue:
        f = queue.popleft()
        for a in letters:
            h = compose(f, gens[a])
            if h not in words:
                words[h] = words[f] + (a,)
                if len(words) > limit:
                    raise RuntimeError("monoid larger than limit")
                queue.append(h)
    return words


def _all_words_are_powers(syn: Syntactic, target: Tuple[int, ...], root: Sequence) -> bool:
    """True if every word whose image is ``target`` is a nonempty power of ``root``."""
    n, k = syn.dfa.n, len(root)
    ident = tuple(range(n))
    seen = {(ident, 0)}
    queue = deque(seen)
    while queue:
        f, j = queue.popleft()
        for a, g in syn.gens.items():
            h = compose(f, g)
            jj = (j + 1) % k if j >= 0 and root[j] == a else -1
            # the empty word never maps to a non-aperiodic element, so (h, 0) is a full power
            if h == target and jj != 0:
                return False
            if (h, jj) not in seen:
                seen.add((h, jj))
                queue.append((h, jj))
    return True


def needed_spectrum(d: DFA) -> Optional[Dict[str, int]]:
    """The periods m_L(rho) > 1, indexed by Lyndon words, or None if there are infinitely many.

    If m_L is nontrivial on finitely many necklaces, every word representing a
    non-aperiodic element of the syntactic monoid is a power of one primitive word,
    namely the root of a shortest representative.  The test below checks exactly this.
    """
    syn = syntactic_monoid(d)
    needed: Dict[str, int] = {}
    for f, w in syn.words.items():
        p = index_and_period(f)[1]
        if p == 1:
            continue
        root = tuple(primitive_root(list(w)))
        if not _all_words_are_powers(syn, f, root):
            return None
        rho = lyndon_rotation("".join(root))
        needed[rho] = max(needed.get(rho, 1), syn.period(root))
    return needed


def divides_spectrum(needed: Optional[Dict[str, int]], spectrum: Dict[str, int]) -> bool:
    """Criterion (ii): m_L(rho) divides M_S(rho) for every necklace rho."""
    if needed is None:
        return False
    return all(spectrum.get(rho, 1) % m == 0 for rho, m in needed.items())


# ------------------------------------------------------------- token side
def image_automaton(m: Minimal, alphabet: Sequence[str]) -> Tuple[DFA, List[str]]:
    """Deterministic automaton for the image tau(Sigma^*) of a minimal transducer."""
    tokens = sorted({t for a in alphabet for outs in m.out[a] for t in outs}
                    | {t for o in m.fin for t in o} | set(m.init_output))
    # NFA: transducer states, one intermediate state per emitted token, and a final state
    eps: Dict[int, List[int]] = {}
    arcs: Dict[Tuple[int, str], List[int]] = {}
    count = [m.n + 1]                     # state m.n is the final state
    final = m.n

    def path(src: int, word: Sequence[str], dst: int) -> None:
        if not word:
            eps.setdefault(src, []).append(dst)
            return
        cur = src
        for i, t in enumerate(word):
            nxt = dst if i == len(word) - 1 else count[0]
            if nxt != dst:
                count[0] += 1
            arcs.setdefault((cur, t), []).append(nxt)
            cur = nxt

    for q in range(m.n):
        for a in alphabet:
            path(q, m.out[a][q], m.trans[a][q])
        path(q, m.fin[q], final)
    start_nfa = count[0]
    count[0] += 1
    path(start_nfa, m.init_output, m.init)

    def closure(states: Iterable[int]) -> FrozenSet[int]:
        todo, seen = list(states), set(states)
        while todo:
            s = todo.pop()
            for t in eps.get(s, ()):
                if t not in seen:
                    seen.add(t)
                    todo.append(t)
        return frozenset(seen)

    start = closure([start_nfa])
    index = {start: 0}
    order = [start]
    rows: List[Dict[str, FrozenSet[int]]] = []
    i = 0
    while i < len(order):
        S = order[i]
        row = {}
        for t in tokens:
            T = closure([d for s in S for d in arcs.get((s, t), ())])
            if T not in index:
                index[T] = len(order)
                order.append(T)
            row[t] = T
        rows.append(row)
        i += 1
    delta = {t: tuple(index[rows[k][t]] for k in range(len(order))) for t in tokens}
    accept = frozenset(k for k, S in enumerate(order) if final in S)
    return DFA(tuple(tokens), delta, 0, accept, len(order)), tokens


def image_of_language(bpe: BPE, d: DFA, transducer: Optional[Minimal] = None) -> DFA:
    """Minimal DFA for the token language tau_S(L) = image(tau_S) intersected with pi^{-1}(L)."""
    m = transducer or minimal(BPEStream(bpe))
    img, tokens = image_automaton(m, list(bpe.alphabet))
    img = minimize(img)
    states = [(i, q) for i in range(img.n) for q in range(d.n)]
    index = {s: k for k, s in enumerate(states)}
    delta = {t: tuple(index[(img.delta[t][i], d.run(t, q))] for (i, q) in states) for t in img.alphabet}
    accept = frozenset(index[(i, q)] for (i, q) in states if i in img.accept and q in d.accept)
    return minimize(DFA(img.alphabet, delta, index[(img.start, d.start)], accept, len(states)))


def image_is_star_free(bpe: BPE, d: DFA, limit: int = 400000,
                       transducer: Optional[Minimal] = None) -> Optional[bool]:
    """Criterion (iii); None if the syntactic monoid exceeds ``limit`` elements."""
    k = image_of_language(bpe, d, transducer)
    try:
        M = generate({t: k.delta[t] for t in k.alphabet}, k.n, limit=limit)
    except RuntimeError:
        return None
    return is_aperiodic(M)


def canonical_by_bigrams(bpe: BPE) -> DFA:
    """Local automaton: every token and every adjacent pair tokenizes to itself."""
    vocab = [t for t in bpe.vocab if bpe.encode(t) == [t]]
    edges = {(s, t) for s in vocab for t in vocab if bpe.encode(s + t) == [s, t]}
    # state 0: start, 1..|V|: last token, |V|+1: sink
    pos = {t: i + 1 for i, t in enumerate(vocab)}
    sink = len(vocab) + 1
    tokens = sorted(set(bpe.vocab))
    delta = {}
    for t in tokens:
        row = []
        for q in range(len(vocab) + 2):
            if t not in pos or q == sink:
                row.append(sink)
            elif q == 0 or (vocab[q - 1], t) in edges:
                row.append(pos[t])
            else:
                row.append(sink)
        delta[t] = tuple(row)
    return DFA(tuple(tokens), delta, 0, frozenset(range(len(vocab) + 1)), len(vocab) + 2)


# ------------------------------------------------------------ constructions
def preimage(bpe: BPE, token_dfa: DFA, transducer: Optional[Minimal] = None) -> DFA:
    """DFA over the characters for tau_S^{-1}(K), K given by a DFA over tokens."""
    m = transducer or minimal(BPEStream(bpe))
    states = [(q, k) for q in range(m.n) for k in range(token_dfa.n)]
    index = {s: i for i, s in enumerate(states)}

    def feed(k: int, word: Sequence[str]) -> int:
        for t in word:
            k = token_dfa.delta[t][k]
        return k

    alphabet = tuple(bpe.alphabet)
    delta = {a: tuple(index[(m.trans[a][q], feed(k, m.out[a][q]))] for (q, k) in states)
             for a in alphabet}
    accept = frozenset(index[(q, k)] for (q, k) in states if feed(k, m.fin[q]) in token_dfa.accept)
    start = index[(m.init, feed(token_dfa.start, m.init_output))]
    return minimize(DFA(alphabet, delta, start, accept, len(states)))


def equivalent(d1: DFA, d2: DFA) -> bool:
    """Language equality of two complete DFAs over the same alphabet."""
    if set(d1.alphabet) != set(d2.alphabet):
        return False
    seen = {(d1.start, d2.start)}
    queue = deque(seen)
    while queue:
        p, q = queue.popleft()
        if (p in d1.accept) != (q in d2.accept):
            return False
        for a in d1.alphabet:
            nxt = (d1.delta[a][p], d2.delta[a][q])
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return True


def restrict(d: DFA, alphabet: Sequence[Hashable]) -> DFA:
    """The same automaton read over a sub-alphabet."""
    return DFA(tuple(alphabet), {a: d.delta[a] for a in alphabet}, d.start, d.accept, d.n)

