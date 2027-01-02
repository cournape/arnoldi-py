# AI note: this script was mostly generated using AI (claude code)
"""
Compute the K eigenvalues with largest real part of a SuiteSparse .mat matrix.

Usage
-----
  mpirun -n 4 python slepc_top_eigs.py --mat af23560.mat --k 10
  python slepc_top_eigs.py --mat af23560.mat --k 10 --ncv 60 --tol 1e-10

Dependencies
------------
  petsc4py, slepc4py, scipy, numpy

Notes
-----
  SuiteSparse .mat files store the matrix under key 'Problem' as a struct,
  with the sparse matrix itself at Problem['A'][0,0].  This loader handles
  that layout as well as the simpler case where the matrix is stored directly
  under a plain key.
"""

import argparse
import os.path
import sys

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)

from utils import (
    WHICH_TO_SORT_SLEPC,
    ConvergenceTracker,
    EigensolverParameters,
    add_complex_argument,
    arnoldi_py_eig,
    as_working_dtype,
    assert_allclose_conjugate,
    check_slepc_dtype,
    find_best_matching,
    load_suitesparse_mat,
    print_residuals,
    slepc_eig,
)


def parse_args() -> argparse.Namespace:
    # Strip PETSc/SLEPc flags (start with -) before argparse sees them
    clean = [a for a in sys.argv[1:] if not a.startswith("-eps")
                                     and not a.startswith("-st")
                                     and not a.startswith("-ksp")
                                     and not a.startswith("-pc")]
    parser = argparse.ArgumentParser(
        description="Compute top-K eigenvalues (largest real part) via SLEPc"
    )
    parser.add_argument("mat_file", help="Path to .mat file")
    parser.add_argument("--nev",    type=int, default=6,
                        help="Number of eigenvalues to compute (default: 6)")
    parser.add_argument("--max-dim",type=int, default=None,
                        help="Krylov subspace dimension (default: max(3k, k+32))")
    parser.add_argument("--tol",    type=float, default=1e-8,
                        help="Convergence tolerance (default: 1e-8)")
    parser.add_argument("--max-it", type=int, default=10_000,
                        help="Maximum iterations (default: 10000)")
    parser.add_argument("--no-monitor", action="store_true",
                        help="Disable per-iteration convergence output")
    parser.add_argument("--which", choices=list(WHICH_TO_SORT_SLEPC), default="LM",
                        help="Which eigenvalues to target: LM (largest magnitude) "
                             "or LR (largest real part). Default: LM")
    parser.add_argument(
        "--p", type=int, default=None, help="P value in Krylov-Schur (unused)"
    )
    add_complex_argument(parser)
    return parser.parse_args(clean)


def main():
    args = parse_args()

    # ── Load matrix ─────────────────────────────────────────────
    A = load_suitesparse_mat(args.mat_file)
    # Both solvers use the dtype of the matrix, or complex128 with --complex,
    # if the PETSc/SLEPc build supports it
    A = as_working_dtype(A, args.complex)
    check_slepc_dtype(A, args.complex)
    m, n = A.shape
    nnz  = A.nnz

    if m != n:
        raise ValueError("Matrix must be square for a standard eigenproblem.")

    parameters = EigensolverParameters.from_cli_args(args, n)
    print(f"Matrix: {args.mat_file}")
    print(f"  shape={n}x{n}, nnz={nnz}, dtype={A.dtype}")
    print(parameters)

    tracker = None if args.no_monitor else ConvergenceTracker()
    vals, vecs, stats = slepc_eig(A, parameters, tracker)

    print_residuals("SLEPC", A, vals, vecs)
    print("--- Perf comparison --")
    print(f"  SLEPC: {stats.matvecs} matvecs in {stats.restarts} iterations  ({stats.elapsed:.2f}s)")
    print("  SLEPc breakdown:")
    print(f"    MatMult (A@x):        {stats.count_matvec}")
    print(f"    STApply       :       {stats.count_st_apply}")
    print(f"    BVOrthogonalizeCol:   {stats.count_ortho}")
    print(f"    BVDotVec (V^H@w):     {stats.count_dot}")
    print(f"    BVMultVec (w-=V*c):   {stats.count_multivec}")
    print(f"    DSSolve (restart):    {stats.count_ds_solve}")

    print(f"\n--- Running partial_schur (p = {parameters.p}) ---")
    ps_vals, ps_vecs, ps_stats = arnoldi_py_eig(A, parameters)
    print(f"  matvecs={ps_stats.matvecs}, elapsed={ps_stats.elapsed:.2f}s for {ps_stats.restarts} iterations")
    print_residuals("Krylov-Schur", A, ps_vals, ps_vecs)

    print("\n--- Perf comparison ---")
    print(f"  SLEPC:        {stats.matvecs} matvecs in {stats.restarts} iterations  ({stats.elapsed:.2f}s)")
    print(f"  partial_schur: {ps_stats.matvecs} matvecs in {ps_stats.restarts} iterations  ({ps_stats.elapsed:.2f}s)")

    # Ensure the eigenvalues match. This check + ensure normalized residuals
    # are close to 0 should be enough to ensure the output is correct.
    x, y = find_best_matching(vals, ps_vals)
    try:
        assert_allclose_conjugate(x, y, rtol=args.tol)
    except AssertionError as e:
        print(e)


if __name__ == "__main__":
    main()
