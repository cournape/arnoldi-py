import numpy as np

from ._callbacks import Callback
from ._decomposition import arnoldi_decompose
from ._errors import HasNotConverged
from ._ortho import DEFAULT_ORTHONORMALIZER
from ._result import PartialSchurResult
from ._utils import (
    Which,
    _schur_eigvals,
    ordered_schur,
    rand_normalized_vector,
    working_dtype,
)


def partial_schur(
    A, nev, *, max_dim=None, stopping_criterion=None, max_restarts=100,
    which="LM", p=None, orthonormalize=None, callback=None, v0=None,
    rng=None,
):
    """ Compute a partial Schur decompositiokn using the Krylov-Schur algorithm

    Parameters
    ----------
    A : ndarray of shape (n, n)
        square matrix to be decomposed. Its dtype gives the precision, single
        or double, of the computation.
    nev : int
        Number of requested eigen pairs, with 1 <= nev < n. For real A, nev + 1
        are returned when nev would split a complex conjugate pair.
    max_dim : int, optional
        Maximum dimension of the Krylov space, with nev < max_dim <= n.
        Defaults to min(max(2 * nev + 1, 20), n).
    which : Which, str or callable
        Which eigenvalues to compute: a Which member or its string value
        ("LM", "LR" or "LI"), or a custom sort function taking an array of
        eigenvalues and returning their indices from most to least wanted.
        Defaults to "LM" (largest magnitude). For real A, "LI" and "SI" are on
        the magnitude of the imaginary part, as ARPACK.
    v0 : ndarray of shape (n,), optional
        Starting vector of the Krylov space. It does not need to be
        normalized. Defaults to a random vector, drawn from rng.
    rng : `numpy.random.Generator`, optional
        Pseudorandom number generator state. When `rng` is None, a new
        `numpy.random.Generator` is created using entropy from the operating
        system. Types other than `numpy.random.Generator` are passed to
        `numpy.random.default_rng` to instantiate a `Generator`.

        It draws the starting vector when v0 is None, and the random vectors
        that extend the Krylov basis after a breakdown (an invariant
        subspace is found), even when v0 is given: pass both v0 and rng for
        results that do not depend on the operating system entropy.

    Returns
    -------
    result : PartialSchurResult
        Result class containing the converged Schur form.

    Raises
    ------
    HasNotConverged
        If not all requested eigenvalues converged within max_restarts.
    """
    dtype = working_dtype(A.dtype)
    is_real = dtype.kind == "f"

    if stopping_criterion is None:
        tol = np.sqrt(np.finfo(dtype).eps)
    else:
        tol = stopping_criterion

    if callable(which):
        sort_function = which
    else:
        sort_function = Which(which).sort_function_for(dtype)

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
    # p is adjusted at each restart, e.g. to keep a conjugate pair: fixed_p
    # keeps the requested value, so that adjustments do not accumulate
    fixed_p = p

    # Using order=F significantly speeds up the cases where orthonormalization
    # is a bottleneck. Observed 3x performance increase in some cases
    V = np.zeros((n, max_dim+1), dtype=dtype, order="F")
    H = np.zeros((max_dim+1, max_dim), dtype=dtype)

    rng = np.random.default_rng(rng)
    if v0 is None:
        v0 = rand_normalized_vector(n, dtype, rng)
    else:
        if is_real and np.iscomplexobj(v0):
            raise ValueError("v0 must be real for real A")
        # Copy, so that normalizing never modifies the caller's array
        v0 = np.array(v0, dtype=dtype, copy=True)
        if v0.shape != (n,):
            raise ValueError(f"v0 must have shape ({n},), got {v0.shape}")
        v0_norm = np.linalg.norm(v0)
        if v0_norm == 0:
            raise ValueError("v0 must be nonzero")
        v0 /= v0_norm
    V[:, 0] = v0

    has_converged = False

    matvecs = 0
    start_dim = 0

    for restart in range(max_restarts):
        callback.on_arnoldi_start(restart, A, V, H, start_dim, max_dim)
        V_a, H_a, m = arnoldi_decompose(
            A, V, H, max_dim=max_dim, start_dim=start_dim,
            orthonormalize=orthonormalize, restart_on_breakdown=True, rng=rng,
        )
        # One matvec per new basis vector, for columns start_dim..m-1
        matvecs += m - start_dim
        callback.on_arnoldi_end(restart, A, V, H, m)

        # On breakdown, arnoldi_decompose extends the basis to max_dim
        assert m == max_dim

        V_active = V_a[:, :m]
        H_active = H_a[:m, :m]

        T, Q = ordered_schur(
            H_active, output="real" if is_real else "complex",
            sort_function=sort_function,
        )
        # In real arithmetic, T is quasi triangular: a nonzero subdiagonal
        # entry is a 2x2 block, i.e. a complex conjugate pair, which cannot be
        # split. starts_pair[k]: a pair starts at column k
        starts_pair = np.zeros(m + 1, dtype=bool)
        if is_real:
            starts_pair[:m-1] = np.diag(T, -1) != 0
        # As ARPACK, nev is increased by 1 when it would split a pair
        nev_a = nev + 1 if starts_pair[nev - 1] else nev

        ## Check convergence
        beta_m, q_m = H_a[-1, -1], Q[m-1, :]
        ritz_values = _schur_eigvals(T)
        approximate_convergence = callback.on_convergence_check(
            restart, A, ritz_values, beta_m, q_m
        )
        if is_real:
            # A pair converges as a whole: both members get the norm of their
            # errors, as ARPACK's Ritz estimates of pairs
            approximate_convergence = _pair_errors(
                approximate_convergence, starts_pair
            )

        n_converged = 0
        for k in range(nev_a):
            if approximate_convergence[k] > tol:
                break
            n_converged += 1
        has_converged = n_converged >= nev_a

        if use_dynamic_p:
            p = n_converged + max(1, int(np.floor((max_dim - n_converged) * keep)))
        else:
            p = fixed_p
        # assert to shut up the type checker
        assert p is not None
        if has_converged:
            p = max(p, nev_a)
        elif starts_pair[p - 1]:
            # Keep the pair, unless that leaves no room to extend the basis
            p = p + 1 if p + 1 < max_dim else p - 1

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
        if has_converged:
            break

        start_dim = p

    n_restarts = restart + 1

    # Truncation keeps at least the converged Schur vectors
    result = PartialSchurResult(
        V[:, :n_converged], H[:n_converged, :n_converged], n_converged, nev,
        n_restarts, matvecs,
    )
    if not has_converged:
        raise HasNotConverged(
            f"{n_converged} of {nev_a} Schur vectors converged after "
            f"{max_restarts} restarts", result,
        )
    return result


def _pair_errors(errors, starts_pair):
    """ errors, with both members of each pair set to the norm of the pair's
    errors.
    """
    errors = np.array(errors, dtype=float)
    for k in np.flatnonzero(starts_pair[:len(errors) - 1]):
        errors[k] = errors[k + 1] = np.hypot(errors[k], errors[k + 1])
    return errors
