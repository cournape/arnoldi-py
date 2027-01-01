""" Hypothesis strategies for eigenvalue problems with a known spectrum.

Building blocks, one concern each:

- multiplicities: how many times each distinct eigenvalue is repeated
- spectra: the eigenvalues, with a given multiplicity and spread
- transforms: an invertible transform X with a given condition number
- unit_vectors: e.g. start vectors
- vectors: of any dtype and scale, subnormal and overflowing norms
  optionally included

Eigenproblems:

- eigenproblems: dense A = X diag(eigenvalues) X^{-1}, Hermitian or not, of
  given multiplicities, spread, and eigenvectors condition number
- diagonal_eigenproblems: A = diag(eigenvalues), so that multiplicities stay
  exact in any precision

Both take the structure of the spectrum as a single multiplicities argument:
the list of multiplicities of the distinct eigenvalues, whose sum is the
dimension n. It is either:

- an int k, shorthand for multiplicities at most k, of the default dimension:
  multiplicities=1 for simple eigenvalues
- a strategy of lists, for full control, e.g. multiplicities(n, k) to fix the
  dimension, or st.lists(st.integers(1, 8), min_size=1, max_size=3) to fix the
  number of distinct eigenvalues

Tests pass the parameters explicitly, so that what a test covers is readable
from its decorator, e.g. simple eigenvalues, Hermitian or not:

    @given(inputs=arnoldi_inputs(eigenproblems(
        hermitian=st.booleans(), multiplicities=1, cond=st.floats(1, 1e3),
    )))

Hypothesis draws the structure (dimension, multiplicities, spread, condition
number) and a seed; numpy draws the values from that seed. This is fast, and
failures shrink to small, readable structures (e.g. n=3, a double eigenvalue)
rather than to arbitrary floats.

Everything is generated in complex128: use Eigenproblem.astype to get the
working precision. Every argument may be a value or a strategy.
"""
import dataclasses

import numpy as np
from hypothesis import assume
from hypothesis import strategies as st

DEFAULT_DIMENSION = st.integers(1, 20)
DEFAULT_SPREAD = st.floats(1, 1e3)

_DTYPE = np.complex128
_SEEDS = st.integers(0, 2**32 - 1)


def _draw(draw, x):
    """ Draw x if it is a strategy, return it as is otherwise. """
    return draw(x) if isinstance(x, st.SearchStrategy) else x


def _rng(draw):
    return np.random.default_rng(draw(_SEEDS))


def _unitary_matrix(n, rng):
    Z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    Q, R = np.linalg.qr(Z)
    # Fix the phases, so that Q is uniformly distributed (Haar measure)
    return Q * (np.diag(R) / np.abs(np.diag(R)))


### Building blocks

@st.composite
def multiplicities(draw, n, max_multiplicity=1):
    """ Multiplicities of the distinct eigenvalues of a spectrum of size n.

    Returns a list of integers in [1, max_multiplicity], summing to n. Shrinks
    towards simple eigenvalues.
    """
    n = _draw(draw, n)
    max_multiplicity = _draw(draw, max_multiplicity)

    counts = draw(st.lists(
        st.integers(1, max_multiplicity), min_size=n, max_size=n,
    ))
    # Keep the shortest prefix summing to at least n, and cut its last count
    cumsum = np.cumsum(counts)
    k = int(np.searchsorted(cumsum, n)) + 1
    counts = counts[:k]
    counts[-1] -= int(cumsum[k - 1]) - n
    return counts


# The multiplicities keyword of eigenproblems shadows the strategy
_multiplicities = multiplicities


def _draw_counts(draw, multiplicities):
    """ Draw the multiplicities argument of the eigenproblems strategies: an
    int k is shorthand for multiplicities at most k of the default dimension.
    """
    # bool is an int: reject it, as multiplicities=True is surely a mistake
    if isinstance(multiplicities, int) and not isinstance(multiplicities, bool):
        multiplicities = _multiplicities(DEFAULT_DIMENSION, multiplicities)
    elif not isinstance(multiplicities, st.SearchStrategy):
        raise TypeError(
            "multiplicities must be an int or a strategy, got "
            f"{multiplicities!r}"
        )
    return draw(multiplicities)


@st.composite
def spectra(draw, counts, *, hermitian=False, spread=DEFAULT_SPREAD):
    """ Eigenvalues, the i-th distinct one repeated counts[i] times.

    Parameters
    ----------
    counts : list of int
        Multiplicities of the distinct eigenvalues, e.g. from multiplicities.
    hermitian : bool
        If True, the eigenvalues are real, of random signs. With spread 1,
        there are at most 2 distinct ones: +1 and -1.
    spread : float >= 1
        Ratio of the largest to the smallest magnitude of the eigenvalues.
        The magnitudes are log-uniformly distributed in [1, spread], with both
        bounds attained when there are at least 2 distinct eigenvalues.

    Returns
    -------
    eigenvalues : ndarray of shape (sum(counts),)
    """
    counts = list(_draw(draw, counts))
    hermitian = _draw(draw, hermitian)
    spread = _draw(draw, spread)
    if not counts or min(counts) < 1:
        raise ValueError(f"counts must be a non empty list of ints >= 1, got {counts}")
    rng = _rng(draw)

    k = len(counts)
    magnitudes = 10.0 ** rng.uniform(0, np.log10(spread), k)
    if k > 1:
        magnitudes[0], magnitudes[-1] = 1, spread

    if hermitian:
        phases = rng.choice([-1, 1], k)
    else:
        phases = np.exp(2j * np.pi * rng.uniform(size=k))

    distinct = magnitudes * phases
    # The distinct eigenvalues must be distinct: rejects collisions, e.g. a
    # Hermitian spectrum of spread 1 has at most 2 distinct eigenvalues, +1
    # and -1
    assume(len(np.unique(distinct)) == k)
    return np.repeat(distinct, counts).astype(_DTYPE)


@st.composite
def transforms(draw, n, *, cond=1.0):
    """ Invertible transform X of dimension n, of condition number cond.

    X = U diag(s) W^H, with U, W random unitary matrices, and s geometrically
    distributed in [1, cond]. The inverse is computed from the same factors,
    so that it is exact up to rounding: no matrix inversion.

    Returns
    -------
    X, X_inv : ndarrays of shape (n, n)
        X is unitary if cond == 1.
    """
    n = _draw(draw, n)
    cond = _draw(draw, cond)
    rng = _rng(draw)

    U = _unitary_matrix(n, rng)
    if cond == 1:
        return U, U.conj().T

    W = _unitary_matrix(n, rng)
    s = np.geomspace(1, cond, n)
    X = (U * s) @ W.conj().T
    X_inv = (W / s) @ U.conj().T
    return X, X_inv


@st.composite
def unit_vectors(draw, n):
    """ Random complex vector of norm 1, e.g. Arnoldi start vector. """
    n = _draw(draw, n)
    rng = _rng(draw)
    v = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    return v / np.linalg.norm(v)


@st.composite
def vectors(draw, dtype, *, extremes=True):
    """ Random real or complex vectors of the given dtype, at any scale.

    The components are spread over up to 60 binades below the largest one,
    of magnitude 2^k, so that 2^k <= norm <= sqrt(n) 2^k.

    The components are always finite. Over most of the exponent range, the
    squares of the norm overflow (k above about maxexp / 2) or underflow (k
    below about minexp / 2), while the norm itself is a normal number, e.g.
    to test a norm for spurious overflow and underflow.

    extremes : bool
        If True, k spans the whole exponent range, so that the norm itself
        may also be subnormal, or above max (its correctly rounded value
        then being inf), both rarely. If False, the norm is always a normal
        number.
    """
    info = np.finfo(dtype)
    n = draw(st.integers(1, 100))
    spread = draw(st.integers(0, 60))
    if extremes:
        # From the smallest subnormal to the largest finite power of 2
        k_min, k_max = int(np.log2(info.smallest_subnormal)), info.maxexp - 1
    else:
        # tiny <= norm <= max, with a factor 2 margin for rounding
        k_min = info.minexp + 1
        k_max = int(np.log2(info.max / np.sqrt(n))) - 1
    k = draw(st.integers(k_min, k_max))
    rng = _rng(draw)

    z = rng.standard_normal(n)
    if np.dtype(dtype).kind == "c":
        z = z + 1j * rng.standard_normal(n)
    z *= 2.0 ** -rng.integers(0, spread + 1, n)
    z /= np.max(np.abs(z))
    z *= 2.0 ** k
    with np.errstate(under="ignore"):
        return z.astype(dtype)


### Eigenproblems

@dataclasses.dataclass
class Eigenproblem:
    A: np.ndarray
    eigenvalues: np.ndarray
    # Eigenvectors, as columns
    X: np.ndarray
    kind: str

    @property
    def n(self):
        return self.A.shape[0]

    @property
    def n_distinct(self):
        return len(np.unique(self.eigenvalues))

    def astype(self, dtype):
        """ The same eigenproblem, rounded to dtype. """
        return Eigenproblem(
            self.A.astype(dtype), self.eigenvalues.astype(dtype),
            self.X.astype(dtype), self.kind,
        )


@st.composite
def eigenproblems(draw, *, hermitian, multiplicities, cond=1.0,
                  spread=DEFAULT_SPREAD):
    """ Dense A = X diag(eigenvalues) X^{-1} with a known spectrum.

    Parameters
    ----------
    hermitian : bool
        If True, A is Hermitian: real eigenvalues, unitary X. Otherwise, the
        eigenvalues are complex. Use st.booleans() for a mix of both.
    multiplicities : int or strategy
        The multiplicities of the distinct eigenvalues: an int k for
        multiplicities at most k (1 for simple eigenvalues), or a strategy of
        lists. See the module docstring. Once A is rounded, repeated
        eigenvalues are clusters of width ~ eps ||A||: see
        diagonal_eigenproblems for exact multiplicities.
    cond : float >= 1
        Condition number of the eigenvectors X, for non Hermitian A only: A
        is normal if cond == 1, non normal otherwise. Ignored for Hermitian A,
        whose eigenvectors are unitary.
    spread : float >= 1
        See spectra.
    """
    hermitian = _draw(draw, hermitian)
    counts = _draw_counts(draw, multiplicities)
    n = sum(counts)
    cond = 1.0 if hermitian else _draw(draw, cond)

    eigenvalues = draw(spectra(counts, hermitian=hermitian, spread=spread))
    X, X_inv = draw(transforms(n, cond=cond))

    A = (X * eigenvalues) @ X_inv
    if hermitian:
        # Exactly Hermitian, despite rounding
        A = (A + A.conj().T) / 2

    if hermitian:
        kind = "hermitian"
    else:
        kind = "normal" if cond == 1 else "nonnormal"
    return Eigenproblem(A, eigenvalues, X, kind)


@st.composite
def diagonal_eigenproblems(draw, *, multiplicities, spread=DEFAULT_SPREAD):
    """ Diagonal A, with complex eigenvalues of the given multiplicities.

    Unlike a dense A = X D X^{-1}, the multiplicities stay exact once A is
    rounded to any precision.

    Parameters
    ----------
    multiplicities : int or strategy
        See eigenproblems.
    spread : float >= 1
        See spectra.
    """
    counts = _draw_counts(draw, multiplicities)
    eigenvalues = draw(spectra(counts, spread=spread))
    n = len(eigenvalues)
    return Eigenproblem(
        np.diag(eigenvalues), eigenvalues, np.eye(n, dtype=_DTYPE), "diagonal",
    )


### Inputs of Krylov methods

@st.composite
def arnoldi_inputs(draw, problems):
    """ (problem, v0, m): an eigenproblem drawn from the given strategy, a
    random unit start vector, and a Krylov dimension m in [1, n].
    """
    problem = draw(problems)
    v0 = draw(unit_vectors(problem.n))
    m = draw(st.integers(1, problem.n))
    return problem, v0, m
