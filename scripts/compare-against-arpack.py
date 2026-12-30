# AI note: this script was mostly generated using AI (claude code)
import argparse
import os.path
import sys

import numpy as np
import scipy.io
import scipy.sparse as sp
from scipy.linalg import toeplitz

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)

from utils import (
    WHICH_TO_SORT,
    EigensolverParameters,
    arnoldi_py_eig,
    arpack_eig,
    assert_allclose_conjugate,
    find_best_matching,
    load_suitesparse_mat,
    optional_int,
    print_residuals,
)

# Default of --p: nev + 7, distinct from --p None (dynamic p)
_DEFAULT_P = object()


def grcar_matrix(n, k=3):
    """Grcar matrix - nonsymmetric Toeplitz with known spectral properties"""
    c = np.zeros(n)
    c[0] = 1
    r = np.zeros(n)
    r[: min(k + 1, n)] = 1
    return toeplitz(c, r)


def clement_matrix(n):
    """Tridiagonal matrix with known eigenvalues"""
    A = np.zeros((n, n))
    for i in range(n - 1):
        A[i, i + 1] = n - i - 1
        A[i + 1, i] = i + 1
    return A


def write_suitesparse_mat(A, path: str) -> None:
    """
    Write a given sparse matrix as a SuiteSparse MATLAB .mat file.
    """
    problem = np.empty((1, 1), dtype=[("A", object)])
    problem["A"][0, 0] = sp.csc_matrix(A)
    scipy.io.savemat(path, {"Problem": problem})


def main():
    parser = argparse.ArgumentParser(
        description="Compare partial_schur against ARPACK on a SuiteSparse matrix."
    )
    parser.add_argument("mat_file", help="Path to the .mat file (SuiteSparse format)")
    parser.add_argument(
        "--nev",
        type=int,
        default=6,
        help="Number of eigenvalues to compute (default: 6)",
    )
    parser.add_argument(
        "--tol", type=float, default=1e-8, help="Convergence tolerance (default: 1e-8)"
    )
    parser.add_argument(
        "--max-dim",
        type=int,
        default=None,
        help="Maximum Krylov space dimension / ARPACK ncv (default: max(2*nev+1, 20))",
    )
    parser.add_argument(
        "--max-it",
        type=int,
        default=10_000,
        help="Maximum number of restarts (default: 10000)",
    )
    parser.add_argument(
        "--p", type=optional_int, default=_DEFAULT_P,
        help="P value in Krylov-Schur, None for dynamic p (default: nev+7)"
    )
    parser.add_argument(
        "--which",
        choices=list(WHICH_TO_SORT),
        default="LM",
        help="Which eigenvalues to target: LM (largest magnitude) "
        "or LR (largest real part). Default: LM",
    )
    parser.add_argument(
        "--complex",
        action="store_true",
        help="Use complex arithmetic for a real matrix (default: real "
        "arithmetic for a real matrix, complex for a complex one)",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Seed of the starting vector, the same for both solvers "
        "(default: 0)",
    )
    args = parser.parse_args()

    nev = args.nev
    tol = args.tol
    max_it = args.max_it
    which = args.which
    sort_function = WHICH_TO_SORT[which]
    p = args.p

    if p is _DEFAULT_P:
        p = nev + 7

    # Load and prepare the matrix
    A_raw = load_suitesparse_mat(args.mat_file)
    n = A_raw.shape[0]
    nnz = A_raw.nnz
    # Both solvers use the same arithmetic: real for a real matrix, unless
    # --complex is given, complex for a complex one
    if args.complex or np.iscomplexobj(A_raw):
        A = A_raw.astype(np.complex128)
    else:
        A = A_raw.astype(np.float64)

    parameters = EigensolverParameters.from_cli_args(args, n)
    parameters.p = p
    print(f"Matrix: {args.mat_file}")
    print(f"  shape={n}x{n}, nnz={nnz}, dtype={A.dtype}")
    print(parameters)

    # Same starting vector for both solvers, real so that it is valid in
    # both arithmetics
    v0 = np.random.default_rng(args.seed).standard_normal(n).astype(A.dtype)

    # ------------------------------------------------------------------
    # ARPACK
    # ------------------------------------------------------------------
    print("\n--- Running ARPACK ---")
    arpack_vals, arpack_vecs, arpack_stats = arpack_eig(A, parameters, v0)
    print(f"  matvecs={arpack_stats.matvecs}, elapsed={arpack_stats.elapsed:.2f}s for {arpack_stats.restarts} iterations")

    # ------------------------------------------------------------------
    # partial_schur
    # ------------------------------------------------------------------
    print(f"\n--- Running partial_schur (p = {parameters.p}) ---")
    ps_vals, ps_vecs, ps_stats = arnoldi_py_eig(A, parameters, v0)
    print(f"  matvecs={ps_stats.matvecs}, elapsed={ps_stats.elapsed:.2f}s for {ps_stats.restarts} iterations")

    # ------------------------------------------------------------------
    # True residuals
    # ------------------------------------------------------------------
    print_residuals("ARPACK", A, arpack_vals, arpack_vecs)
    print_residuals("partial_schur", A, ps_vals, ps_vecs)

    # ------------------------------------------------------------------
    # Matvec comparison
    # ------------------------------------------------------------------
    arpack_matvecs = arpack_stats.matvecs
    ps_matvecs = ps_stats.matvecs
    pct = (ps_matvecs - arpack_matvecs) / arpack_matvecs * 100
    direction = "more" if pct >= 0 else "fewer"

    print("\n--- Perf comparison ---")
    print(f"  ARPACK:        {arpack_matvecs} matvecs in {arpack_stats.restarts} iterations  ({arpack_stats.elapsed:.2f}s)")
    print(f"  partial_schur: {ps_matvecs} matvecs in {ps_stats.restarts} iterations  ({ps_stats.elapsed:.2f}s)")
    print(f"  partial_schur uses {abs(pct):.1f}% {direction} matvecs than ARPACK")

    # print(arpack_vals)
    # print(ps_vals)

    # Ensure the eigenvalues match. This check + ensure normalized residuals
    # are close to 0 should be enough to ensure the output is correct.
    x, y = find_best_matching(arpack_vals, ps_vals)
    try:
        assert_allclose_conjugate(x, y, rtol=args.tol)
    except AssertionError as e:
        print(e)


if __name__ == "__main__":
    main()
