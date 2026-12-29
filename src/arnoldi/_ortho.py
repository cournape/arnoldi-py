""" Orthonormalization of a vector against an orthonormal basis.

The orthonormalizers share the breakdown test of ARPACK (dnaitr), Kahan's
"twice is enough" algorithm (Parlett, The Symmetric Eigenvalue Problem,
section 6.9): a Gram-Schmidt pass is accepted if it keeps more than
1/sqrt(2) of the norm of its input, else a second pass is done, and if
that one does not either, w is numerically in the span of V: breakdown.

1/sqrt(2) comes from the DGKS criterion (Daniel, Gragg, Kaufman, Stewart,
1976). The rounding errors of a pass are of the order of eps ||w||, the norm
of its input, so that its output r is contaminated by span(V) in proportion
to eps ||w|| / ||r|| = eps / sin(phi), phi the angle between w and span(V).
Keeping more than 1/sqrt(2) of the norm, i.e. phi > 45 degrees, bounds that
amplification by sqrt(2): r is orthogonal to V to working precision.
"""
import numpy as np
from scipy.linalg import get_blas_funcs

M_SQRT1_2 = np.sqrt(0.5)

_BLAS_FUNCS = {
    np.dtype(dtype): get_blas_funcs(("nrm2", "gemv"), dtype=dtype)
    for dtype in (np.float32, np.float64, np.complex64, np.complex128)
}


def _blas_funcs(w, V):
    """ nrm2 and gemv BLAS functions for the working precision of w and V,
    and the real scalar type of that precision.

    f2py's nrm2 returns a python float: casting it to the real scalar type
    gives beta the working precision, as for numpy based orthonormalizers.
    """
    dtype = np.result_type(w, V)
    try:
        nrm2, gemv = _BLAS_FUNCS[dtype]
    except KeyError:
        raise ValueError(f"Unsupported dtype {dtype}") from None
    return nrm2, gemv, np.finfo(dtype).dtype.type


def _gs_pass(w, V, h, gemv):
    """ One classical Gram-Schmidt pass: w -= V V^H w, h += V^H w.

    The coefficients V^H w are all computed from the input w, with one
    matrix-vector product, and w is updated with a second one.
    """
    tmp = gemv(1.0, V, w, trans=2)
    h += tmp
    w -= gemv(1.0, V, tmp)


def _mgs_pass(w, V, h):
    """ One modified Gram-Schmidt pass: w -= V V^H w, h += V^H w.

    Same result as _gs_pass in exact arithmetic, but w is updated after each
    column v_i of V, so that the coefficient of v_i is computed from w
    already orthogonalized against v_1, ..., v_{i-1}. It loses less
    orthogonality than _gs_pass, but is a python loop instead of two BLAS
    calls.
    """
    for i in range(V.shape[1]):
        coeff = np.vdot(V[:, i], w)
        h[i] += coeff
        w -= coeff * V[:, i]


def dgks_mgs(w, V, h):
    """ Orthonormalization using Modified Gram-Schmidt, with a second pass
    when the DGKS criterion shows that the first one lost orthogonality.

    Parameters
    ----------
    w: ndarray of shape (n,)
        The array to orthonormalize (modified in place)
    V: ndarray of shape (n, j)
        The orthonormal basis to orthonormalize against
    h: ndarray of shape (j,)
        The array to accumulate the scalar products (modified in place)

    Returns
    -------
    beta: float
        the final norm of w after orthonormalization
    breakdown: bool
        True if w is in the span of V up to rounding errors: the second
        Gram-Schmidt pass also kept at most 1/sqrt(2) of the norm of its
        input. Always True if w is 0.
    """
    h[:] = 0
    before = nrm2(w)

    _mgs_pass(w, V, h)
    after = nrm2(w)
    # DGKS criterion: a second pass only if the first one lost orthogonality
    if after > M_SQRT1_2 * before:
        return after, False

    _mgs_pass(w, V, h)
    beta = nrm2(w)
    return beta, not beta > M_SQRT1_2 * after


def dgks_gs(w, V, h):
    """ Orthonormalization using classical Gram-Schmidt, with a second pass
    when the DGKS criterion shows that the first one lost orthogonality.

    Parameters
    ----------
    w: ndarray of shape (n,)
        The array to orthonormalize (modified in place)
    V: ndarray of shape (n, j)
        The orthonormal basis to orthonormalize against
    h: ndarray of shape (j,)
        The array to accumulate the scalar products (modified in place)

    Returns
    -------
    beta: float
        the final norm of w after orthonormalization
    breakdown: bool
        True if w is in the span of V up to rounding errors: the second
        Gram-Schmidt pass also kept at most 1/sqrt(2) of the norm of its
        input. Always True if w is 0.

    Notes
    -----
    Using DGKS criterion for double orthonormalization with standard Gram
    Schmidt (GS) is enough, and modified GS superfluous. In Python, GS can
    be implemented without a loop so will be significantly faster. See "On
    the loss of orthogonality in the Gram-Schmidt orthogonalization process",
    from Giraud, Langou, Rozložník (2005) for details.
    """
    blas_nrm2, gemv, real = _blas_funcs(w, V)
    h[:] = 0
    before = blas_nrm2(w)

    _gs_pass(w, V, h, gemv)
    after = blas_nrm2(w)
    # DGKS criterion: a second pass only if the first one lost orthogonality
    if after > M_SQRT1_2 * before:
        return real(after), False

    _gs_pass(w, V, h, gemv)
    beta = blas_nrm2(w)
    return real(beta), not beta > M_SQRT1_2 * after


def double_gs(w, V, h):
    """ Orthonormalization using classical Gram-Schmidt, always with two
    passes.

    Parameters
    ----------
    w: ndarray of shape (n,)
        The array to orthonormalize (modified in place)
    V: ndarray of shape (n, j)
        The orthonormal basis to orthonormalize against
    h: ndarray of shape (j,)
        The array to accumulate the scalar products (modified in place)

    Returns
    -------
    beta: float
        the final norm of w after orthonormalization
    breakdown: bool
        True if w is in the span of V up to rounding errors: the second
        Gram-Schmidt pass kept at most 1/sqrt(2) of the norm of its input,
        i.e. of the output of the first pass. Always True if w is 0.
    """
    blas_nrm2, gemv, real = _blas_funcs(w, V)
    h[:] = 0

    _gs_pass(w, V, h, gemv)
    after = blas_nrm2(w)

    _gs_pass(w, V, h, gemv)
    beta = blas_nrm2(w)
    return real(beta), not beta > M_SQRT1_2 * after


# Same algorithms as above, with all the BLAS calls through numpy, hence our
# own nrm2: PyPI wheels of numpy and scipy each bundle their own OpenBLAS,
# whose thread pools contend for the cores when numpy and scipy BLAS calls
# alternate, e.g. up to 10x slower Gram-Schmidt passes in Krylov-Schur.
def nrm2(w):
    """ 2-norm of the real or complex vector w, robust to overflow and
    underflow, as BLAS nrm2.

    sqrt(vdot(w, w)), unless ||w||^2 overflows or underflows (below n * tiny,
    the squares rounded to subnormals lose precision). Then the reference
    BLAS algorithm (Hammarling): scale * sqrt(sum (t / scale)^2), t the real
    and imaginary parts of w, scale = max |t|.
    """
    sq = np.vdot(w, w).real
    if np.isfinite(sq) and sq >= w.size * np.finfo(sq.dtype).tiny:
        return np.sqrt(sq)

    if np.iscomplexobj(w):
        t = np.concatenate([w.real, w.imag])
    else:
        t = w.copy()
    np.abs(t, out=t)
    scale = np.max(t, initial=0)
    if scale == 0 or not np.isfinite(scale):
        # w is 0, or has an inf or nan: its norm is scale
        return scale
    t /= scale
    return scale * np.sqrt(np.dot(t, t))


def _numpy_gs_pass(w, V, h):
    """ One classical Gram-Schmidt pass, as _gs_pass, through numpy.

    V^H w is computed as conj(V^T conj(w)): V.T is a view, while V.conj().T
    would copy V.
    """
    tmp = (V.T @ w.conj()).conj()
    h += tmp
    w -= V @ tmp


def dgks_gs_numpy(w, V, h):
    """ Orthonormalization using classical Gram-Schmidt, with a second pass
    when the DGKS criterion shows that the first one lost orthogonality.

    Same algorithm, parameters and returns as dgks_gs, with all the BLAS
    calls through numpy instead of scipy.
    """
    h[:] = 0
    before = nrm2(w)

    _numpy_gs_pass(w, V, h)
    after = nrm2(w)
    # DGKS criterion: a second pass only if the first one lost orthogonality
    if after > M_SQRT1_2 * before:
        return after, False

    _numpy_gs_pass(w, V, h)
    beta = nrm2(w)
    return beta, not beta > M_SQRT1_2 * after


DEFAULT_ORTHONORMALIZER = dgks_gs_numpy
