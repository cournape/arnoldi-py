"""
Script to benchmark SLEPCs, ARPACK and our implementations across different set
of parameters for a given matrix.

See the script plot-stress-test.py about plotting the results.
"""
import argparse
import ast
import csv
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from utils import (
    ConvergenceTracker,
    EigensolverParameters,
    add_complex_argument,
    arnoldi_py_eig,
    arpack_eig,
    as_working_dtype,
    assert_allclose_conjugate,
    check_slepc_dtype,
    find_best_matching,
    load_suitesparse_mat,
    print_residuals,
    slepc_eig,
)

TOL = 1e-8
MAX_RESTARTS = 100_000

def main():
    parser = argparse.ArgumentParser(
        description="Compare partial_schur against ARPACK on a SuiteSparse matrix."
    )
    parser.add_argument("mat_file", help="Path to the .mat file (SuiteSparse format)")
    parser.add_argument("-o", "--output-path", help="CSV Out path", default=None)
    parser.add_argument("-p", "--parameters-path", help="CSV of parameters", default=None)
    parser.add_argument(
        "--p-mode", choices=["static", "dynamic", "both"], default="static",
        help="Whether to run krylov-schur with static p, dynamic p (p=None), or both (default: static)",
    )
    add_complex_argument(parser)

    args = parser.parse_args()

    if args.output_path is None:
        args.output_path = Path(args.mat_file).with_suffix(".csv")

    if args.parameters_path is None:
        parameters_list = []
        for which in ["LM", "LR"]:
            parameters_list.extend([
                EigensolverParameters(10, 20, TOL, MAX_RESTARTS, 16, which),
                EigensolverParameters(12, 30, TOL, MAX_RESTARTS, 21, which),
                EigensolverParameters(20, 40, TOL, MAX_RESTARTS, 30, which),
                EigensolverParameters(30, 50, TOL, MAX_RESTARTS, 40, which),
                EigensolverParameters(35, 80, TOL, MAX_RESTARTS, 60, which),
                EigensolverParameters(45, 100, TOL, MAX_RESTARTS, 70, which),
            ])
    else:
        def decomment(fp):
            for line in fp:
                if not line.startswith("#"):
                    yield line

        with open(args.parameters_path, "rt", newline="") as fp:
            reader = csv.DictReader(decomment(fp))
            parameters_list = [
                EigensolverParameters(
                    int(d["nev"]),
                    int(d["ncv"]),
                    float(d["tol"]),
                    int(d["max_restarts"]),
                    ast.literal_eval(d["p"]),
                    d["which"],
                )
                for d in reader
            ]

    A_raw = load_suitesparse_mat(args.mat_file)
    n = A_raw.shape[0]
    nnz = A_raw.nnz
    # All solvers use the dtype of the matrix, or complex128 with --complex,
    # if the PETSc/SLEPc build supports it: checked before any solve
    A = as_working_dtype(A_raw, args.complex)
    check_slepc_dtype(A, args.complex)
    print(f"Matrix: {args.mat_file}")
    print(f"  shape={n}x{n}, nnz={nnz}, dtype={A.dtype}")

    tracker = ConvergenceTracker()

    with open(args.output_path, "wt") as fp:
        fieldnames = ["method", "dtype", "nev", "ncv", "tol", "max_restarts",
                      "p", "which", "elapsed", "matvecs", "restarts",
                      "match"]
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()

        for parameters in parameters_list:
            print(parameters)
            print("Running ARPACK ...")
            arpack_vals, arpack_vecs, arpack_stats = arpack_eig(A, parameters)
            print("Running SLEPc ...")
            slepc_vals, slepc_vecs, slepc_stats = slepc_eig(A, parameters, tracker)

            # Determine which krylov-schur variants to run
            ks_runs = []
            if args.p_mode in ("static", "both"):
                ks_runs.append(("krylov-schur-static", parameters))
            if args.p_mode in ("dynamic", "both"):
                dynamic_params = EigensolverParameters(
                    parameters.nev, parameters.ncv, parameters.tol,
                    parameters.max_restarts, None, parameters.which,
                )
                ks_runs.append(("krylov-schur-dynamic", dynamic_params))

            for ks_method, ks_params in ks_runs:
                print(f"Running {ks_method} ...")
                ps_vals, ps_vecs, ps_stats = arnoldi_py_eig(A, ks_params)

                print(f"\n--- Perf comparison ({ks_method}) ---")
                print(f"  ARPACK:        {arpack_stats.matvecs} matvecs in {arpack_stats.restarts} iterations  ({arpack_stats.elapsed:.2f}s)")
                print(f"  {ks_method}:   {ps_stats.matvecs} matvecs in {ps_stats.restarts} iterations  ({ps_stats.elapsed:.2f}s)")
                print(f"  SLEPc:         {slepc_stats.matvecs} matvecs in {slepc_stats.restarts} iterations  ({slepc_stats.elapsed:.2f}s)")

                x, y = find_best_matching(arpack_vals, ps_vals)
                try:
                    assert_allclose_conjugate(y, x, rtol=parameters.tol)
                    match = True
                except AssertionError as e:
                    match = False
                    print(f"\033[31m!!! ARPACK and {ks_method} don't match !!!\033[0m")
                    print(e)

                print_residuals("ARPACK", A, arpack_vals, arpack_vecs)
                print_residuals(ks_method, A, ps_vals, ps_vecs)

                row = {
                    "method": ks_method,
                    "dtype": ps_stats.dtype,
                    "nev": parameters.nev,
                    "ncv": parameters.ncv,
                    "tol": parameters.tol,
                    "max_restarts": parameters.max_restarts,
                    "p": ks_params.p,
                    "which": parameters.which,
                    "elapsed": ps_stats.elapsed,
                    "matvecs": ps_stats.matvecs,
                    "restarts": ps_stats.restarts,
                    "match": match,
                }
                writer.writerow(row)

            # Write arpack and slepc rows (once per parameter set)
            for method, stats in [("arpack", arpack_stats), ("slepc", slepc_stats)]:
                row = {
                    "method": method,
                    "dtype": stats.dtype,
                    "nev": parameters.nev,
                    "ncv": parameters.ncv,
                    "tol": parameters.tol,
                    "max_restarts": parameters.max_restarts,
                    "p": parameters.p,
                    "which": parameters.which,
                    "elapsed": stats.elapsed,
                    "matvecs": stats.matvecs,
                    "restarts": stats.restarts,
                    "match": match,
                }
                writer.writerow(row)

if __name__ == "__main__":
    main()
