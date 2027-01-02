import enum

import numpy as np
from scipy.linalg import schur
from scipy.linalg.lapack import ctrexc, dtrexc, strexc, ztrexc


def working_dtype(dtype):
    """ The dtype of the computations for a matrix of the given dtype.

    As scipy's ARPACK wrapper: float32, float64, complex64 and complex128 are
    kept, other dtypes that can be cast to float64 (e.g. integers) give
    float64, and the rest raise a ValueError.
    """
    dtype = np.dtype(dtype)
    if dtype.char in "fdFD":
        return dtype
    if np.can_cast(dtype, np.float64):
        return np.dtype(np.float64)
    raise ValueError(
        f"Unsupported dtype {dtype}: expected float32, float64, complex64 or "
        "complex128"
    )


def to_complex(A):
    """ A converted to the complex dtype of its precision, e.g. complex64 for
    float32 A, for the algorithms that only support complex arithmetic.
    """
    dtype = np.promote_types(working_dtype(A.dtype), np.complex64)
    if A.dtype == dtype:
        return A
    return A.astype(dtype)


def rand_normalized_vector(n, dtype=np.float64, rng=None):
    """ Random vector of norm 1, drawn from rng.

    Its components are standard normal: for complex dtypes, the real and
    imaginary parts are independent standard normal.

    Parameters
    ----------
    n : int
        Size of the vector.
    dtype : dtype
        dtype of the vector.
    rng : `numpy.random.Generator`, optional
        Pseudorandom number generator state. When `rng` is None, a new
        `numpy.random.Generator` is created using entropy from the operating
        system. Types other than `numpy.random.Generator` are passed to
        `numpy.random.default_rng` to instantiate a `Generator`.
    """
    rng = np.random.default_rng(rng)
    v = rng.standard_normal(n)
    if np.dtype(dtype).kind == "c":
        v = v + 1j * rng.standard_normal(n)
    v = v.astype(dtype)
    v /= np.linalg.norm(v)

    return v


# The sort functions use a stable argsort, so that ties keep their original
# order. This makes tie-breaking deterministic (e.g. which Ritz value
# ordered_schur moves first), and makes sort_function(x) return
# arange(len(x)) when x is already ordered, even with tied keys.
def arg_largest_magnitude(x):
    return np.argsort(-np.abs(x), kind="stable")


def arg_largest_real(x):
    return np.argsort(-np.real(x), kind="stable")


def arg_largest_imag(x):
    return np.argsort(-np.imag(x), kind="stable")


def arg_smallest_magnitude(x):
    return np.argsort(np.abs(x), kind="stable")


def arg_smallest_real(x):
    return np.argsort(np.real(x), kind="stable")


def arg_smallest_imag(x):
    return np.argsort(np.imag(x), kind="stable")


# In real arithmetic, as ARPACK (dsortc): LI and SI sort on the magnitude of
# the imaginary part, so that the members of a conjugate pair are equally
# wanted
def arg_largest_abs_imag(x):
    return np.argsort(-np.abs(np.imag(x)), kind="stable")


def arg_smallest_abs_imag(x):
    return np.argsort(np.abs(np.imag(x)), kind="stable")


class Which(enum.Enum):
    """ Which eigenvalues to compute, using ARPACK/scipy naming.

    Which("LM") gives Which.LARGEST_MAGNITUDE, and `sort_function` gives the
    function that returns the indices of its argument, ordered from most to
    least wanted.
    """
    LARGEST_MAGNITUDE = "LM"
    LARGEST_REAL = "LR"
    LARGEST_IMAG = "LI"
    SMALLEST_MAGNITUDE = "SM"
    SMALLEST_REAL = "SR"
    SMALLEST_IMAG = "SI"

    @property
    def sort_function(self):
        return _WHICH_TO_SORT_FUNCTION[self]

    def sort_function_for(self, dtype):
        """ The sort function for computations in the given dtype. """
        if np.dtype(dtype).kind == "f":
            return _REAL_WHICH_TO_SORT_FUNCTION.get(self, self.sort_function)
        return self.sort_function


_WHICH_TO_SORT_FUNCTION = {
    Which.LARGEST_MAGNITUDE: arg_largest_magnitude,
    Which.LARGEST_REAL: arg_largest_real,
    Which.LARGEST_IMAG: arg_largest_imag,
    Which.SMALLEST_MAGNITUDE: arg_smallest_magnitude,
    Which.SMALLEST_REAL: arg_smallest_real,
    Which.SMALLEST_IMAG: arg_smallest_imag,
}

_REAL_WHICH_TO_SORT_FUNCTION = {
    Which.LARGEST_IMAG: arg_largest_abs_imag,
    Which.SMALLEST_IMAG: arg_smallest_abs_imag,
}


_TREXC_FUNCTION = {
    np.dtype("float32"): strexc,
    np.dtype("float64"): dtrexc,
    np.dtype("complex64"): ctrexc,
    np.dtype("complex128"): ztrexc,
}

def _schur_eigvals(T):
    """Eigenvalues of the Schur form T, in diagonal order.

    T must be in the format returned by LAPACK (e.g. scipy.linalg.schur, or
    after reordering with trexc). In the real case, T is quasi upper triangular:
    real eigenvalues are 1x1 blocks (zero subdiagonal entry), and each complex
    conjugate pair is a 2x2 block in standard form [[a, b], [c, a]] with
    b * c < 0, whose eigenvalues are a +/- i * sqrt(|b|) * sqrt(|c|). The
    eigenvalue with positive imaginary part comes first, as in LAPACK.

    Not meant for arbitrary quasi triangular matrices: a 2x2 block with unequal
    diagonal entries gives wrong eigenvalues.
    """
    w = np.diag(T).astype(np.result_type(T.dtype, 1j))
    if np.iscomplexobj(T):
        return w

    # Only 2x2 blocks have a nonzero subdiagonal entry: 1x1 blocks keep a
    # zero imaginary part.
    starts = np.flatnonzero(np.diag(T, -1))
    b = T[starts, starts + 1]
    c = T[starts + 1, starts]
    imag = np.sqrt(np.abs(b)) * np.sqrt(np.abs(c))
    w[starts] += 1j * imag
    w[starts + 1] -= 1j * imag
    return w


def ordered_schur(a, output="real", *, sort_function=None):
    """Schur decomposition with eigenvalues sorted by the given sorting
    function. In the real case, conjugate pairs stay together as 2x2 blocks.
    """
    if sort_function is None:
        sort_function = arg_largest_magnitude

    T, Z = schur(a, output=output)
    trexc_function = _TREXC_FUNCTION[T.dtype]
    n = T.shape[0]

    target = 0
    while target < n:
        source = target + sort_function(_schur_eigvals(T)[target:])[0]
        if source != target:
            # + 1 is because Fortran/trexc function are 1-based indexing
            T, Z, info = trexc_function(T, Z, source + 1, target + 1)
            if info != 0:
                raise np.linalg.LinAlgError(f"trexc failed (info={info})")
        # Advance by the size of the block now at target (1, or 2 for a pair)
        target += 2 if target + 1 < n and T[target + 1, target] != 0 else 1

    return T, Z
