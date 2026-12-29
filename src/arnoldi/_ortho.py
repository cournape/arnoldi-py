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


def dgks_mgs(w: np.ndarray, V: np.ndarray, h: np.ndarray, tol: float=1e-8,
             eta=M_SQRT1_2):
    """ Reorthonormalization using Modified Gram-Schmidt, with DGKS-controlled
    double re-orthonormalization

    Parameters
    ----------
    w: ndarray of shape (n,)
        The array to orthonormalize
    V: ndarray of shape (n, j)
        The basis to orthonormalize against
    h: ndarray of shape (j,)
        The array to accumulate the scalar products (modified in place)
    tol: float
        Breakdown tolerance, relative to the norm of w before
        orthonormalization: w is in the span of V if its norm after
        orthonormalization is <= tol * its norm before. Being relative, the
        test does not depend on the scaling of w, e.g. on the norm of A for
        w = A v.
    eta: float
        Double reorthonormalization will be done if norm(w after ortho) /
        norm(w before ortho) < eta

    Returns
    -------
    beta: float
        the final norm of w after orthonormalization
    breakdown: bool
        True if w could not be orthonormalized against V, i.e. when w is in the
        span of V. Always True if w is 0
    """
    j = V.shape[1]

    before = np.linalg.norm(w)

    # Modified Gram-Schmidt (MGS) for orthonormalization
    for i in range(j):
        h[i] = np.vdot(V[:, i], w)
        w -= h[i] * V[:, i]

    after = np.linalg.norm(w)

    # DGKS criterian for double MGS
    if after < eta * before:
        for i in range(j):
            coeff = np.vdot(V[:, i], w)
            h[i] += coeff
            w -= coeff * V[:, i]

    beta = np.linalg.norm(w)
    return beta, beta <= tol * before


def dgks_gs(w: np.ndarray, V: np.ndarray, h: np.ndarray, tol: float=1e-8,
            eta=M_SQRT1_2):
    """ Double reorthonormalization using Gram-Schmidt, with DGKS criterion to
    trigger double orthonormalization.

    Parameters
    ----------
    w: ndarray of shape (n,)
        The array to orthonormalize
    V: ndarray of shape (n, j)
        The basis to orthonormalize against
    h: ndarray of shape (j,)
        The array to accumulate the scalar products (modified in place)
    tol: float
        Breakdown tolerance, relative to the norm of w before
        orthonormalization: w is in the span of V if its norm after
        orthonormalization is <= tol * its norm before. Being relative, the
        test does not depend on the scaling of w, e.g. on the norm of A for
        w = A v.
    eta: float
        Double reorthonormalization will be done if norm(w after ortho) /
        norm(w before ortho) < eta

    Returns
    -------
    beta: float
        the final norm of w after orthonormalization
    breakdown: bool
        True if w could not be orthonormalized against V, i.e. when w is in the
        span of V. Always True if w is 0

    Notes
    -----

    Using DGKS criterion for double orthonormalization with standard Gram
    Schmidt (GS) is enough, and modified GS superfluous. In Python, GS can
    be implemented without a loop so will be significantly faster. See "On
    the loss of orthogonality in the Gram-Schmidt orthogonalization process",
    from Giraud, Langou, Rozložník (2005) for details.
    """
    j = V.shape[1]
    nrm2, gemv, real = _blas_funcs(w, V)

    beta_before = nrm2(w)

    tmp = gemv(1.0, V, w, trans=2)
    h[:j+1] = tmp
    w -= gemv(1.0, V, tmp)

    beta = nrm2(w)

    # DGKS criterian for double MGS
    if beta < beta_before * eta:
        tmp = gemv(1.0, V, w, trans=2)
        h[:j+1] += tmp
        w -= gemv(1.0, V, tmp)
        beta = nrm2(w)

    beta = real(beta)
    return beta, beta <= tol * beta_before


def double_gs(w: np.ndarray, V: np.ndarray, h: np.ndarray, tol: float=1e-8):
    """ Double reorthonormalization using Gram-Schmidt

    Parameters
    ----------
    w: ndarray of shape (n,)
        The array to orthonormalize
    V: ndarray of shape (n, j)
        The basis to orthonormalize against
    h: ndarray of shape (j,)
        The array to accumulate the scalar products (modified in place)
    tol: float
        Breakdown tolerance, relative to the norm of w before
        orthonormalization: w is in the span of V if its norm after
        orthonormalization is <= tol * its norm before. Being relative, the
        test does not depend on the scaling of w, e.g. on the norm of A for
        w = A v.

    Returns
    -------
    beta: float
        the final norm of w after orthonormalization
    breakdown: bool
        True if w could not be orthonormalized against V, i.e. when w is in the
        span of V. Always True if w is 0

    """
    j = V.shape[1]
    nrm2, gemv, real = _blas_funcs(w, V)

    beta_before = nrm2(w)

    tmp = gemv(1.0, V, w, trans=2)
    h[:j+1] = tmp
    w -= gemv(1.0, V, tmp)

    tmp = gemv(1.0, V, w, trans=2)
    h[:j+1] += tmp
    w -= gemv(1.0, V, tmp)
    beta = real(nrm2(w))

    return beta, beta <= tol * beta_before


DEFAULT_ORTHONORMALIZER = dgks_gs
