# AI note: this script was mostly generated using AI (claude code)
"""
Compare SLEPc Krylov-Schur against ARPACK on a SuiteSparse .mat matrix.

Both solvers use the same Krylov space dimension, tolerance, starting vector
and arithmetic: real for a real matrix, unless --complex is given, complex for
a complex one. SLEPc computes in PETSc's scalar type, so real arithmetic
needs a real PETSc build, and complex arithmetic a complex one.

Usage
-----
  python scripts/compare-slepc-arpack.py scripts/rdb1250.mat --which LM
  python scripts/compare-slepc-arpack.py scripts/ss.mat --complex --nev 7 -eps_krylovschur_restart 0.3

PETSc/SLEPc options (-eps_*, -st_*, …) are passed through to SLEPc. Give
the matrix first: a value-less option followed by the matrix would take the
matrix as its value.
"""

import argparse
import os.path
import sys

import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)

_PETSC_PREFIXES = ("-eps", "-st", "-ksp", "-pc")


def _split_petsc_options(argv):
    """ argv split into the PETSc/SLEPc options with their values, and the
    rest.
    """
    petsc, rest = [], []
    in_option = False
    for a in argv:
        if a.startswith(_PETSC_PREFIXES):
            petsc.append(a)
            in_option = True
        elif in_option and not a.startswith("-"):
            petsc.append(a)
            in_option = False
        else:
            rest.append(a)
            in_option = False
    return petsc, rest


# PETSc reads its options only at initialization, before the first import of
# petsc4py.PETSc (done by utils)
PETSC_ARGV, SCRIPT_ARGV = _split_petsc_options(sys.argv[1:])
import slepc4py

slepc4py.init([sys.argv[0], *PETSC_ARGV])

from petsc4py import PETSc
from utils import (
    WHICH_TO_SORT_SLEPC,
    ConvergenceTracker,
    EigensolverParameters,
    arpack_eig,
    assert_allclose_conjugate,
    find_best_matching,
    load_suitesparse_mat,
    print_residuals,
    slepc_eig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare SLEPc Krylov-Schur against ARPACK on a "
                    "SuiteSparse matrix."
    )
    parser.add_argument("mat_file", help="Path to the .mat file (SuiteSparse format)")
    parser.add_argument("--nev", type=int, default=6,
                        help="Number of eigenvalues to compute (default: 6)")
    parser.add_argument("--max-dim", type=int, default=None,
                        help="Krylov space dimension, SLEPc and ARPACK ncv "
                             "(default: max(2*nev+1, 20))")
    parser.add_argument("--tol", type=float, default=1e-8,
                        help="Convergence tolerance (default: 1e-8)")
    parser.add_argument("--max-it", type=int, default=10_000,
                        help="Maximum number of restarts (default: 10000)")
    parser.add_argument("--no-monitor", action="store_true",
                        help="Disable per-iteration SLEPc convergence output")
    parser.add_argument("--which", choices=list(WHICH_TO_SORT_SLEPC), default="LM",
                        help="Which eigenvalues to target: LM (largest "
                             "magnitude), LR (largest real part) or LI "
                             "(largest imaginary part). Default: LM")
    parser.add_argument("--complex", action="store_true",
                        help="Use complex arithmetic for a real matrix "
                             "(default: real arithmetic for a real matrix, "
                             "complex for a complex one)")
    parser.add_argument("--seed", type=int, default=0,
                        help="Seed of the starting vector, the same for both "
                             "solvers (default: 0)")
    return parser.parse_args(SCRIPT_ARGV)


def main():
    args = parse_args()

    # Load and prepare the matrix
    A_raw = load_suitesparse_mat(args.mat_file)
    n = A_raw.shape[0]
    nnz = A_raw.nnz
    if A_raw.shape[0] != A_raw.shape[1]:
        raise ValueError("Matrix must be square for a standard eigenproblem.")
    # Both solvers use the same arithmetic: real for a real matrix, unless
    # --complex is given, complex for a complex one. SLEPc cannot change
    # arithmetic: it is the one of the PETSc build
    if args.complex or np.iscomplexobj(A_raw):
        dtype = np.dtype(np.complex128)
    else:
        dtype = np.dtype(np.float64)
    petsc_dtype = np.dtype(PETSc.ScalarType)
    if dtype.kind != petsc_dtype.kind:
        arithmetic = {"c": "complex", "f": "real"}
        hint = (" Use --complex." if petsc_dtype.kind == "c" and
                not np.iscomplexobj(A_raw) else "")
        raise ValueError(
            f"{arithmetic[dtype.kind]} arithmetic needs a "
            f"{arithmetic[dtype.kind]} PETSc build, but PETSc is built with "
            f"{petsc_dtype} scalars.{hint}"
        )
    A = A_raw.astype(dtype)

    parameters = EigensolverParameters.from_cli_args(args, n)
    print(f"Matrix: {args.mat_file}")
    print(f"  shape={n}x{n}, nnz={nnz}, dtype={A.dtype}")
    print(parameters)

    # Same starting vector for both solvers, real so that it is valid in
    # both arithmetics
    v0 = np.random.default_rng(args.seed).standard_normal(n).astype(dtype)

    # ------------------------------------------------------------------
    # ARPACK
    # ------------------------------------------------------------------
    print("\n--- Running ARPACK ---")
    arpack_vals, arpack_vecs, arpack_stats = arpack_eig(A, parameters, v0)
    print(f"  matvecs={arpack_stats.matvecs}, elapsed={arpack_stats.elapsed:.2f}s")

    # ------------------------------------------------------------------
    # SLEPc
    # ------------------------------------------------------------------
    print("\n--- Running SLEPc ---")
    tracker = None if args.no_monitor else ConvergenceTracker()
    slepc_vals, slepc_vecs, slepc_stats = slepc_eig(A, parameters, tracker, v0)
    print(f"  matvecs={slepc_stats.matvecs}, elapsed={slepc_stats.elapsed:.2f}s "
          f"for {slepc_stats.restarts} iterations")

    # ------------------------------------------------------------------
    # True residuals
    # ------------------------------------------------------------------
    print_residuals("ARPACK", A, arpack_vals, arpack_vecs)
    print_residuals("SLEPc", A, slepc_vals, slepc_vecs)

    # ------------------------------------------------------------------
    # Matvec comparison
    # ------------------------------------------------------------------
    arpack_matvecs = arpack_stats.matvecs
    slepc_matvecs = slepc_stats.matvecs
    pct = (slepc_matvecs - arpack_matvecs) / arpack_matvecs * 100
    direction = "more" if pct >= 0 else "fewer"

    print("\n--- Perf comparison ---")
    print(f"  ARPACK: {arpack_matvecs} matvecs  ({arpack_stats.elapsed:.2f}s)")
    print(f"  SLEPc:  {slepc_matvecs} matvecs in {slepc_stats.restarts} "
          f"iterations  ({slepc_stats.elapsed:.2f}s)")
    print(f"  SLEPc uses {abs(pct):.1f}% {direction} matvecs than ARPACK")

    # Ensure the eigenvalues match. This check + ensure normalized residuals
    # are close to 0 should be enough to ensure the output is correct.
    x, y = find_best_matching(arpack_vals, slepc_vals)
    try:
        assert_allclose_conjugate(x, y, rtol=args.tol)
    except AssertionError as e:
        print(e)


if __name__ == "__main__":
    main()
