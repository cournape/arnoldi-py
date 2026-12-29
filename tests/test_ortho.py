import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from arnoldi._ortho import dgks_gs, dgks_gs_numpy, dgks_mgs, double_gs, nrm2

from .strategies import vectors

norm = np.linalg.norm

ORTHONORMALIZERS = [dgks_mgs, dgks_gs, double_gs, dgks_gs_numpy]

# (rtol, atol) per dtype
TOLERANCES = {
    np.dtype(np.complex128): (1e-10, 1e-12),
    np.dtype(np.complex64): (1e-4, 1e-5),
    np.dtype(np.float64): (1e-10, 1e-12),
    np.dtype(np.float32): (1e-4, 1e-5),
}

DTYPES = [
    np.complex128,
    np.complex64,
    np.float64,
    np.float32,
]


def _random(shape, dtype, rng):
    x = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.standard_normal(shape)
    return x.astype(dtype)


def random_basis(n, j, dtype, rng):
    Q, _ = np.linalg.qr(_random((n, j), dtype, rng))
    return np.asfortranarray(Q)


def random_vector(n, dtype, rng):
    return _random(n, dtype, rng)


@pytest.mark.parametrize("orthonormalize", ORTHONORMALIZERS)
@pytest.mark.parametrize("dtype", DTYPES)
class TestOrthonormalizers:
    def test_orthogonal(self, orthonormalize, dtype):
        ## Given
        rng = np.random.default_rng(0)
        n, j = 50, 10
        rtol, atol = TOLERANCES[np.dtype(dtype)]

        V = random_basis(n, j, dtype, rng)
        w = random_vector(n, dtype, rng)
        w0 = w.copy()
        h = np.zeros(j, dtype=dtype)

        ## When
        beta, breakdown = orthonormalize(w, V, h)

        ## Then
        assert not breakdown
        # w is orthogonal to V
        np.testing.assert_allclose(V.conj().T @ w / beta, 0, atol=atol)
        # w0 = V h + w, and beta is the norm of w
        np.testing.assert_allclose(V @ h + w, w0, rtol=rtol, atol=atol)
        np.testing.assert_allclose(beta, np.linalg.norm(w), rtol=rtol)

    def test_breakdown_on_zero(self, orthonormalize, dtype):
        ## Given
        rng = np.random.default_rng(0)
        n, j = 50, 10

        V = random_basis(n, j, dtype, rng)
        w = np.zeros(n, dtype=dtype)
        h = np.zeros(j, dtype=dtype)

        ## When
        beta, breakdown = orthonormalize(w, V, h)

        ## Then
        assert breakdown
        assert beta == 0
        np.testing.assert_array_equal(h, 0)

    @pytest.mark.parametrize("seed", range(20))
    def test_in_span(self, orthonormalize, dtype, seed):
        # w in the span of V leaves rounding noise after the first pass. It
        # is either discarded (breakdown), or, when it survives the second
        # pass, kept as a valid new direction: orthogonal to V to working
        # precision. Either way, beta is at the rounding level of ||w||.
        ## Given
        rng = np.random.default_rng(seed)
        n, j = 50, 10
        _, atol = TOLERANCES[np.dtype(dtype)]
        eps = np.finfo(dtype).eps

        V = random_basis(n, j, dtype, rng)
        x = random_vector(j, dtype, rng)
        w = V @ x
        w0 = w.copy()
        h = np.zeros(j, dtype=dtype)

        ## When
        beta, breakdown = orthonormalize(w, V, h)

        ## Then
        assert beta <= n * eps * np.linalg.norm(w0)
        np.testing.assert_allclose(h, x, rtol=0, atol=n * eps * norm(x))
        if not breakdown:
            np.testing.assert_allclose(V.conj().T @ w / beta, 0, atol=atol)

    @pytest.mark.parametrize("scale", [1e-10, 1.0, 1e10])
    def test_small_new_direction(self, orthonormalize, dtype, scale):
        # A genuine new direction is kept, however small relative to w: here
        # 1e3 eps, below any tolerance based breakdown test, e.g. sqrt(eps),
        # but well above the rounding level. Whatever the scale of w.
        ## Given
        rng = np.random.default_rng(0)
        n, j = 50, 10
        _, atol = TOLERANCES[np.dtype(dtype)]
        delta = 1e3 * np.finfo(dtype).eps

        Q = random_basis(n, j + 1, dtype, rng)
        V, u = np.asfortranarray(Q[:, :j]), Q[:, j]
        x = random_vector(j, dtype, rng)
        x /= norm(x)
        w = (scale * (V @ x + delta * u)).astype(dtype)
        h = np.zeros(j, dtype=dtype)

        ## When
        beta, breakdown = orthonormalize(w, V, h)

        ## Then
        assert not breakdown
        np.testing.assert_allclose(beta, scale * delta, rtol=1e-2)
        np.testing.assert_allclose(V.conj().T @ w / beta, 0, atol=atol)
        # w / beta is u, up to a phase
        np.testing.assert_allclose(abs(np.vdot(u, w / beta)), 1, rtol=1e-2)

    def test_working_precision(self, orthonormalize, dtype):
        # The computation runs in the precision of the inputs: beta has the
        # real dtype matching w
        ## Given
        rng = np.random.default_rng(0)
        n, j = 50, 10

        V = random_basis(n, j, dtype, rng)
        w = random_vector(n, dtype, rng)
        h = np.zeros(j, dtype=dtype)

        ## When
        beta, _ = orthonormalize(w, V, h)

        ## Then
        assert np.asarray(beta).dtype == np.finfo(dtype).dtype
        assert w.dtype == dtype
        assert h.dtype == dtype


### Extreme scales
#
# w at a scale 2^k where its squares overflow or underflow: a norm computed as
# sqrt(sum |w_i|^2), e.g. np.linalg.norm, breaks there, not nrm2.

EXTREME_SCALES = [
    *[(np.complex64, k) for k in (-80, -70, 70, 120)],
    *[(np.complex128, k) for k in (-900, -550, 550, 1000)],
]


@pytest.mark.parametrize("orthonormalize", ORTHONORMALIZERS)
@pytest.mark.parametrize("dtype, k", EXTREME_SCALES)
def test_extreme_scales(orthonormalize, dtype, k):
    ## Given
    rng = np.random.default_rng(0)
    n, j = 50, 10
    _, atol = TOLERANCES[np.dtype(dtype)]

    V = random_basis(n, j, dtype, rng)
    w = random_vector(n, dtype, rng) * 2.0 ** k
    h = np.zeros(j, dtype=dtype)

    ## When
    beta, breakdown = orthonormalize(w, V, h)

    ## Then: w / beta is orthonormal to V
    assert not breakdown
    q = w / beta
    np.testing.assert_allclose(norm(q), 1, rtol=atol)
    np.testing.assert_allclose(V.conj().T @ q, 0, atol=atol)


### nrm2

NRM2_DTYPES = [np.float32, np.float64, np.complex64, np.complex128]


@pytest.mark.parametrize("dtype", NRM2_DTYPES)
@given(data=st.data())
def test_nrm2_accuracy(dtype, data):
    ## Given
    w = data.draw(vectors(dtype))
    info = np.finfo(dtype)
    # Accurate, and does not overflow or underflow in its computations
    expected = math.hypot(*w.real.tolist(), *w.imag.tolist())

    ## When
    with np.errstate(under="ignore"):
        actual = nrm2(w)

    ## Then
    assert actual.dtype == info.dtype
    error = abs(float(actual) - expected)
    if expected > float(info.max):
        # At the overflow threshold, rounding may go either way
        assert actual == np.inf or error <= 2 * info.eps * expected
    else:
        # To the subnormal spacing for subnormal norms
        assert error <= 2 * info.eps * expected + info.smallest_subnormal
