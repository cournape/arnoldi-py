import dataclasses

import numpy as np
import numpy.linalg as nlin

from ._errors import ArnoldiBreakdownError
from ._ortho import DEFAULT_ORTHONORMALIZER
from ._utils import arg_largest_magnitude, rand_normalized_vector, working_dtype

norm = nlin.norm


# Number of random vectors tried to extend the basis after a breakdown, as
# ARPACK's getv0
_MAX_BREAKDOWN_RETRIES = 5


def arnoldi_decompose(A, V, H, *, start_dim=0, max_dim=None,
                      orthonormalize=None, restart_on_breakdown=False,
                      rng=None):
    """Run the arnoldi decomposition for square matrix a of dimension n.

    Parameters
    ----------
    A : ndarray of shape (n, n)
        square matrix to be decomposed
    V : ndarray of shape (n, m+1)
        the krylov basis built by the Arnoldi decomposition
    H : ndarray of shape (m+1, m)
        H[:m, :m] is the Hessenberg matrix built by the Arnoldi decomposition
    max_dim : int
        Max dimension of the Krylov space. By default, guessed from V.shape
    orthonormalize : callable, optional
        orthonormalize(w, V, h) -> (beta, breakdown), see the functions of
        arnoldi._ortho. Defaults to dgks_gs.
    restart_on_breakdown : bool
        What to do on a breakdown, i.e. when the new vector w = A v_j is in
        the span of the basis up to rounding errors, as decided by
        orthonormalize: the Krylov space is then an invariant subspace of A.
        If False, stop and return the decomposition built so far,
        with the last vector of V and the coupling entry of H set to 0. If
        True, do as ARPACK: set the coupling entry of H to 0, and continue
        with a random vector orthogonal to the current basis. H is then
        block upper triangular, and the Ritz pairs of the invariant block
        are exact. If the basis already spans the whole space, the residual
        vector is set to 0.
    rng : `numpy.random.Generator`, optional
        Pseudorandom number generator state, for the random vectors of
        restart_on_breakdown. When `rng` is None, a new
        `numpy.random.Generator` is created using entropy from the operating
        system. Types other than `numpy.random.Generator` are passed to
        `numpy.random.default_rng` to instantiate a `Generator`.

    Returns
    -------
    Va : ndarray of shape (n, max_dim+1)
    Ha : ndarray of shape (max_dim+1, max_dim)
    n_iter : int
        <= max_dim. The number of iterations actually run. Is lower than
        max_dim in case of a breakdown, and restart_on_breakdown is False
    """
    dtype = working_dtype(A.dtype)
    if V.dtype != dtype or H.dtype != dtype:
        raise ValueError(
            f"V and H must be {dtype} for A of dtype {A.dtype}, got V: "
            f"{V.dtype}, H: {H.dtype}"
        )

    if orthonormalize is None:
        orthonormalize = DEFAULT_ORTHONORMALIZER
    rng = np.random.default_rng(rng)

    n = A.shape[0]
    m = V.shape[1] - 1

    assert A.shape[1] == n, "A is expected to be square matrix"
    assert V.shape == (n, m+1), "V must have the same number of rows as A"
    assert H.shape == (m+1, m), f"H must be {m+1, m}, is {H.shape}"

    if max_dim is None:
        max_dim = m

    assert max_dim <= m, "max_dim > m violated"

    for j in range(start_dim, max_dim):
        w = V[:, j+1]
        w[:] = A @ V[:, j]

        beta, breakdown = orthonormalize(w, V[:, :j+1], H[:j+1, j])
        if breakdown:
            if not restart_on_breakdown:
                max_dim = j + 1
                # Discard the residual left by orthonormalization, at the
                # rounding level of ||A v_j||: it is not a basis vector
                V[:, max_dim] = 0
                H[max_dim, j] = 0
                return V[:, :max_dim+1], H[:max_dim+1, :max_dim], max_dim
            # Decouple the invariant subspace, and extend the basis with a new
            # direction. Even at the last column, the residual vector must be
            # a valid basis vector: Krylov-Schur restarts from it.
            H[j + 1, j] = 0
            _extend_basis(w, V[:, :j+1], orthonormalize, rng)
        else:
            H[j + 1, j] = beta
            w /= beta

    return V[:, :max_dim+1], H[:max_dim+1, :max_dim], max_dim


def _extend_basis(w, V, orthonormalize, rng):
    """ Set w to a random unit vector orthogonal to the orthonormal basis V,
    drawn from the Generator rng.

    If V already spans the whole space, set w to 0 instead.
    """
    n, j = V.shape
    if j == n:
        w[:] = 0
        return

    h = np.empty(j, dtype=V.dtype)
    for _ in range(_MAX_BREAKDOWN_RETRIES):
        w[:] = rand_normalized_vector(n, V.dtype, rng)
        beta, breakdown = orthonormalize(w, V, h)
        if not breakdown:
            w /= beta
            return

    raise ArnoldiBreakdownError(
        "Could not build an Arnoldi factorization: no random vector "
        f"orthogonal to the {j} basis vectors found"
    )


@dataclasses.dataclass
class RitzDecomposition:
    values: np.ndarray
    vectors: np.ndarray

    # The approximate residuals
    approximate_residuals: np.ndarray

    @classmethod
    def from_v_and_h(cls, V, H, n_ritz, *, max_dim=None, sort_function=None):
        """
        Compute the ritz decomposition for the Arnoldi decomposition V and H. Assumes
        A * V[:, :m] = V[:, :m] * H[:m, :m] + H[m, m-1] * (V[:, m] * e_m^H)

        Parameters
        ----------
        V : ndarray of shape (n, max_dim+1)
            The orthonormal basis of the matrix from Arnoldi
        H : ndarray of shape (max_dim+1, max_dim)
            The upper Hessenberg matrix decomposed from Arnoldi
        n_ritz : int
            The number of ritz values/vectors to extract
        max_dim : int, optional
            If given, the number of vectors to consider in V. If not given,
            assumed to be the number of V's columns
        """
        # For a given ritz value/vector pair lambda_i / u_i, we have
        #
        #   ||A u_i - lambda_i u_i|| = h[m, m-1] * |<e_m, s_i^m>|
        #
        # where u_i = V_m * s_i^m is ritz vector for ritz value lambda_i and
        # e_m the m^th vector basis, in other words <e_m, s_i^m> is the last
        # component of s_i
        #
        # In practice, this is may not hold for complex cases, which is why we
        # keep the right hand side in the attribute approximate_residuals
        max_dim = max_dim or V.shape[1] - 1

        assert H.shape[0] > max_dim
        assert H.shape[1] >= max_dim
        assert V.shape[1] > max_dim
        assert n_ritz <= max_dim

        V_m = V[:, :max_dim]
        H_m = H[:max_dim, :max_dim]

        if sort_function is None:
            sort_function = arg_largest_magnitude

        eigvals, eigvecs = nlin.eig(H_m)
        ind = sort_function(eigvals)[:n_ritz]
        S = eigvecs[:, ind]

        ritz_values = eigvals[ind]
        ritz_vectors = V_m @ S

        approximate_residuals = np.abs(H[max_dim, max_dim-1] * S[-1])
        return cls(
            ritz_values,
            ritz_vectors,
            approximate_residuals,
        )

    def compute_true_residuals(self, A):
        """The "true" residuals of this ritz decomposition, i.e.

            res[i] = ||A @ v_i - lambda_i * v_i||

        for the ritz vector v_i and ritz value lambda_i

        Notes
        -----
        This is expensive as it requires projection back into the original
        matrix A
        """
        return norm(A @ self.vectors - self.values * self.vectors, axis=0)
