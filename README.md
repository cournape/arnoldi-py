# Arnoldi

This is an attempt to write an eigensolver for sparse matrices that only relies
on NumPy and BLAS/LAPACK, without depending on ARPACK. Ultimately, the hope is
to be a viable replacement for scipy.sparse.linalg.eigs, and remove the fortran
dependency.

## How to install

The project is using uv. Assuming you have uv installed, simply do

``` shell
uv sync
```

## Example of usage

```python
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigs

from arnoldi import partial_schur

# Random sparse, non-symmetric matrix
A = sp.random_array((1_000, 1_000), density=0.01, rng=0, format="csr")
K = 5

# Partial Schur form A Q = Q T, for the K eigenvalues of largest real part
result = partial_schur(A, K, max_dim=20, which="LR")
print(f"Converged in {result.n_matvecs} matvecs")

# Convert the Schur form into eigenpairs
vals, vecs = result.extract_eigenpairs()
for val, vec in zip(vals, vecs.T):
    residual = np.linalg.norm(A @ vec - val * vec)
    print(f"eigenvalue {val:.6f}, residual {residual:.2e}")

# Same eigenvalues as ARPACK (scipy.sparse.linalg.eigs), up to the order
arpack_vals = eigs(A, K, ncv=20, which="LR", return_eigenvectors=False)
distances = np.abs(vals[:, None] - arpack_vals[None, :]).min(axis=1)
assert distances.max() < 1e-6, distances
```

It is not recommended for real use yet. I expect the API to change, especially
in terms of convergence tracking and history.

For more complex examples, look at the scripts [SLEPC
script](scripts/compare-against-slepc.py) and [ARPACK
script](scripts/compare-against-arpack.py).  It can compare ARPACK and SLEPc (to
be installed separately) against this implementation for matrices in the sparse
suite.

## Why ?

ARPACK-NG is a fortran library for sparse eigen solvers. It has the following issues:

- the fortran code is not thread-safe. In particular, it is not re-entrant
- it does not incorporate some of the more recent improvements discovered for
  large problems, e.g. A Krylov-Schur Algorithm for Large Eigenproblems, G. W.
  Stewart, SIAM J. Matrix Anal. Appl., Vol. 23, No. 3, pp. 601–614

Additional advantages:

- ARPACK codebase is arcane and difficult to follow, while the core of this
implementation is ~100 LOC of python code
- Performance impacts are limited: preliminary benchmarks shows comparable
performance, and sometimes better performance than ARPACK (thanks to
Krylov-Schur algorithm)
- Implementation opens the door to further improvements, including block Schur
(more efficient and allows to find eigenpairs with multiplicity > 1),
GPU-optimized implementation through array-api support, etc.
- Easier to instrument/extend the code thanks to Callback design ala Keras.
Examples include different orthogonalization scheme, different convergence
checks, etc.

## AI policy

This project follows the [SciPy AI
policy](https://docs.scipy.org/doc/scipy/dev/conduct/ai_policy.html), as it is a
candidate to be incorporated into the SciPy codebase. AI tools such as Claude
are used for code review, literature review, understanding alternative,
license-compatible implementations, and writing code. All the code is reviewed
by a human, who remains responsible for it.

## TODO

For a first 1.0 release:

- [x] Fundamental support for arbitrary matrices, largest eigen values only
  - [x] basic arnoldi decomp w/ tests
  - [x] add a key set of test matrices, using sparse matrix suite + synthetic
      (Markov, Laplace, etc.)
  - [x] convergence tracking on Ritz values
  - [x] explicit restart support with deflation
  - [x] Krylov-schur method
  - [x] customizable orthonormalization
- [x] Try to reach parity w/ ARPACK within 2x speed/memory usage
  - [x] compare MGS vs double GS w/ DGKS vs others in terms of precision
  - [x] implement scenario loading from csv
  - [x] implement dynamic p
  - ~~[ ] implement locking~~ less needed for KS -> post 1.0
- [ ] Simple to add
  - [x] rng explicit pass + tests that ensure no implied randomness (full reproducibility)
  - [x] use result class (PartialSchurResult), with the converged part
  available on non-convergence (HasNotConverged)
  - [ ] rethink the history tracking API
  - [ ] use arpack convergence tracking instead of our own by default
  - ~~[ ] LinearOperator support -> enable SHIFT/Inverse mode (S* and sigma
  support)~~ LinearOperator not needed, and we will make an ARPACK-compatible
  backend for scipy.sparse's eigs to get shift invert for free
  - [x] handle happy breakdown in Krylov-Schur
  - [x] Single precision
  - [x] Real arithmetic support
- [ ] Tracking capabilities
  - [x] callback setup to enable 1) tracking key operations and 2) track
  invariants
  - [ ] implement time spend tracking in our implementation / SLEPCs and
  profiling support for scipy eigs (ARPACK)
- [ ] optimize for the case of Hermitian/symmetric matrices (Lanczos). A
  hermitian=True flag on the existing solver gets most of the value. It should:
  - use the sharper stopping test
  - use eigh for the small projected problem (H made Hermitian), sorted with
  the real-line which modes;
  - return real eigenvalues and orthonormal vectors.
- [ ] add support for generalized eigen problems
- [ ] E2E matrix test suite + benchmark speed / memory usage against ARPACK
  and SLEPC
  - [ ] Establish tiers of matrices sets, over mode and dtype
  - [ ] Reproduce performance ratios from 2025 paper ARPACK vs SLEPC
  - [ ] try alternative methods (e.g. FEAST) for cases SLEPC/ARPACK fail on
  (e.g. olm5000 LR nev >= 22)
- [ ] Arpack emulation to be a swap-in replacement for scipy.sparse eigs/eigsh,
  and pas the full test suite
- [ ] remove obsolete code (ortho, explicit restarts, etc.)

Post 1.0:

- [ ] investigate locking and which cases it helps / makes worse
- [ ] tests for invariant subspsaces instead of eigenpairs
- [ ] more extensive property tests for parts of the algorithms that have clear
invariants
- [ ] optimization:
  - [x] optimize orthonormalization
  - [ ] ensure memory space is mostly V and nothing else as function of input
  size
  - [ ] block Krylov-Schur ?
  - [ ] test GPU/NPU optimization for orthonormalization
  - [ ] array api support and tests
  - [ ] randomized projectsion from 2025 paper and benchmark it

## Existing alternative implementations

- julia
  - [The Arnoldi method with Krylov-Schur restart, natively in pure Julia](https://github.com/JuliaLinearAlgebra/ArnoldiMethod.jl/)
    - According to
    [https://discourse.julialang.org/t/ann-arnoldimethod-jl-v0-4/110604](https://discourse.julialang.org/t/ann-arnoldimethod-jl-v0-4/110604),
    it is more stable than ARPACK.
    - implementation ~ 2k julia (not including tests)
    - license compatible with SciPy (MIT-like)

## References

- Mathematical references:
  - [Lecture Notes on Solving Large Scale Eigenvalue
  Problems](https://people.inf.ethz.ch/arbenz/ewp/Lnotes) by Prof. Dr. Peter
  Arbenz from the Computer Science Department at ETH. See in particular the
  [latest version of the
  notes](https://people.inf.ethz.ch/arbenz/ewp/Lnotes/lsevp.pdf)
  - [Templates for the Solution of Algebraic Eigenvalue Problems: a Practical
  Guide](https://www.netlib.org/utk/people/JackDongarra/etemplates/book.html).
  Overview on numerical methods for eigen values, including dense and sparse
  - [A shifted block Lanczos algorithm for solving sparse symmetric generalized eigenproblems.](https://www.nas.nasa.gov/assets/nas/pdf/techreports/1991/rnr-91-012.pdf)
  - [Applied Numerical Linear Algebra](http://www.stat.uchicago.edu/~lekheng/courses/302/demmel/)
  - [Implicit application of polynomial filters in a k-step Arnoldi method](https://ntrs.nasa.gov/api/citations/19930004220/downloads/19930004220.pdf)
    - [An Implicitly Restarted Lanczos Method for Large Symmetric
    Eigenvalue Problems](http://etna.mcs.kent.edu/vol.2.1994/pp1-21.dir/pp1-21.ps):
    a specialization of the implicit ARNOLDI to the hermitian operator case.
  - [Thick-Restart Lanczos Method For Large Symmetric Eigen Values
  Problems](https://sdm.lbl.gov/~kewu/ps/trlan-siam.pdf): a special case of
  Krylov-Schur for Hermitian operators
  - [NUMERICAL METHODS FOR LARGE EIGENVALUE
  PROBLEMS](https://www-users.cse.umn.edu/~saad/eig_book_2ndEd.pdf): 2nd
  edition, only covers up to early 1990s techniques (explicit/implicit
  restarted Arnoldi). It explains clearly deflation, locking and gives some
  numerical examples that can be used as reference.
