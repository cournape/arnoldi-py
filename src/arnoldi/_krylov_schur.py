import numpy as np

from ._callbacks import Callback
from ._decomposition import arnoldi_decompose
from ._explicit_restarts import History
from ._ortho import DEFAULT_ORTHONORMALIZER
from ._utils import Which, ordered_schur, rand_normalized_vector


def partial_schur(
    A, nev, *, max_dim=None, stopping_criterion=None, max_restarts=100,
    which="LM", p=None, orthonormalize=None, callback=None, v0=None,
):
    """ Compute a partial Schur decompositiokn using the Krylov-Schur algorithm

    Parameters
    ----------
    A : ndarray of shape (n, n)
        square matrix to be decomposed. Its dtype gives the precision, single
        or double, of the computation.
    nev : int
        Number of requested eigen pairs, with 1 <= nev < n
    max_dim : int, optional
        Maximum dimension of the Krylov space, with nev < max_dim <= n.
        Defaults to min(max(2 * nev + 1, 20), n).
    which : Which, str or callable
        Which eigenvalues to compute: a Which member or its string value
        ("LM", "LR" or "LI"), or a custom sort function taking an array of
        eigenvalues and returning their indices from most to least wanted.
        Defaults to "LM" (largest magnitude).
    v0 : ndarray of shape (n,), optional
        Starting vector of the Krylov space. It does not need to be
        normalized. Defaults to a random vector.
    """
    # Complex, in the precision of A, e.g. complex64 for float32 A
    dtype = np.promote_types(A.dtype, np.complex64)

    if stopping_criterion is None:
        tol = np.sqrt(np.finfo(dtype).eps)
    else:
        tol = stopping_criterion

    sort_function = which if callable(which) else Which(which).sort_function

    if orthonormalize is None:
        orthonormalize = DEFAULT_ORTHONORMALIZER

    assert max_restarts > 0

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"A must be a square matrix, got shape {A.shape}")
    n = A.shape[0]

    if not 1 <= nev < n:
        raise ValueError(f"nev must satisfy 1 <= nev < n = {n}, got {nev}")

    if max_dim is None:
        max_dim = min(max(2 * nev + 1, 20), n)
    else:
        # max_dim > nev: the Krylov space needs room beyond the wanted Ritz
        # pairs to restart. max_dim <= n: the space cannot be bigger than C^n.
        if not nev < max_dim <= n:
            raise ValueError(
                f"max_dim must satisfy nev = {nev} < max_dim <= n = {n}, "
                f"got {max_dim}"
            )

    if callback is None:
        callback = Callback()

    # p is the size of the active size after compression. If None, use
    # "dynamic" p. In that case, we will use same logic as SLEPc:
    #   p = nconv + max(1, floor(max_dim - nconv) * keep)
    keep = 0.5
    if p is None:
        use_dynamic_p = True
    else:
        use_dynamic_p = False
        assert nev <= p < max_dim

    # Using order=F significantly speeds up the cases where orthonormalization
    # is a bottleneck. Observed 3x performance increase in some cases
    V = np.zeros((n, max_dim+1), dtype=dtype, order="F")
    H = np.zeros((max_dim+1, max_dim), dtype=dtype)

    if v0 is None:
        v0 = rand_normalized_vector(n, dtype)
    else:
        # Copy, so that normalizing never modifies the caller's array
        v0 = np.array(v0, dtype=dtype, copy=True)
        if v0.shape != (n,):
            raise ValueError(f"v0 must have shape ({n},), got {v0.shape}")
        v0_norm = np.linalg.norm(v0)
        if v0_norm == 0:
            raise ValueError("v0 must be nonzero")
        v0 /= v0_norm
    V[:, 0] = v0

    history = History.from_k(nev)
    has_converged = False

    matvecs = 0
    start_dim = 0

    for restart in range(max_restarts):
        callback.on_arnoldi_start(restart, A, V, H, start_dim, max_dim)
        V_a, H_a, m = arnoldi_decompose(
            A, V, H, max_dim=max_dim, start_dim=start_dim, invariant_tol=tol,
            orthonormalize=orthonormalize, restart_on_breakdown=True,
        )
        # One matvec per new basis vector, for columns start_dim..m-1
        matvecs += m - start_dim
        callback.on_arnoldi_end(restart, A, V, H, m)

        # On breakdown, arnoldi_decompose extends the basis to max_dim
        assert m == max_dim

        V_active = V_a[:, :m]
        H_active = H_a[:m, :m]

        T, Q = ordered_schur(H_active, output="complex", sort_function=sort_function)

        ## Check convergence
        beta_m, q_m = H_a[-1, -1], Q[m-1, :]
        ritz_values = np.diag(T)
        approximate_convergence = callback.on_convergence_check(
            restart, A, ritz_values, beta_m, q_m
        )

        for k in range(nev):
            # restarts[k] == 0: k has not converged before
            if approximate_convergence[k] <= tol and history.restarts[k] == 0:
                history.matvecs[k] = matvecs
                history.restarts[k] = restart + 1

        n_converged = 0
        for k in range(nev):
            if approximate_convergence[k] > tol:
                break
            n_converged += 1

        if use_dynamic_p:
            p = n_converged + max(1, int(np.floor((max_dim - n_converged) * keep)))
        # assert to shut up the type checker
        assert p is not None

        ## Truncation
        Qp = Q[:, :p]
        Tp = T[:p, :p]

        V[:, :p] = V_active @ Qp
        # Not a typo: we copy the last vector of the non truncated orthonormal
        # basis as the last vector of the truncated basis
        V[:, p] = V[:, m]

        # Resetting H to 0 is critical in the case of dynamic p w/o locking,
        # as p may decrease between iterations  in this case. Without resetting
        # to 0, Arnoldi decomposition would use some obsolete data, breaking
        # the Arnoldi invariants.
        old_coupling = H_a[-1, :m].copy()
        H[:] = 0

        H[:p, :p] = Tp
        H[p, :p] = old_coupling @ Qp

        callback.on_restart_end(
            restart, n_converged, ritz_values, approximate_convergence
        )
        has_converged = n_converged >= nev
        if has_converged:
            break

        start_dim = p

    history.total_matvecs = matvecs
    history.total_restarts = restart + 1

    if not has_converged:
        raise ValueError("Has not converged !")
    schur_vecs = V[:, :nev]
    schur_mat = H[:nev, :nev]

    # Note: returns same order as schur
    return schur_vecs, schur_mat, history
