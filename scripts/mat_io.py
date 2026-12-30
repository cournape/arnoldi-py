# AI note: this script was generated using AI (claude code)
"""Read the sparse matrix of a SuiteSparse MATLAB .mat file.

MAT files up to v7 are read with scipy.io.loadmat. v7.3 files, used by
SuiteSparse for the large matrices (e.g. ss, stokes, vas_stokes_4M), are HDF5
files, read with h5py: a sparse matrix is a group with the CSC arrays data, ir
(row indices) and jc (column pointers), and its number of rows in the
MATLAB_sparse attribute.
"""
import numpy as np
import scipy.io
import scipy.sparse as sp


def load_suitesparse_mat(path) -> sp.csr_matrix:
    """ The matrix Problem.A of the SuiteSparse .mat file at path, as CSR. """
    try:
        data = scipy.io.loadmat(path, squeeze_me=False)
    except NotImplementedError:  # v7.3, i.e. HDF5
        return _load_v73(path)

    # SuiteSparse struct layout: prob is a (1,1) structured array, the matrix
    # lives at field 'A'
    prob = data.get("Problem")
    if prob is not None:
        A = prob[0, 0]["A"]
        if sp.issparse(A):
            return sp.csr_matrix(A)

    raise ValueError(f"No sparse matrix found in {path!r}")


def _load_v73(path):
    try:
        import h5py
    except ImportError:
        raise ImportError(
            f"{path} is a MATLAB v7.3 file: reading it needs h5py "
            "(uv pip install h5py)"
        ) from None

    with h5py.File(path, "r") as f:
        A = f.get("Problem/A")
        if not isinstance(A, h5py.Group) or "MATLAB_sparse" not in A.attrs:
            raise ValueError(f"No sparse matrix found in {path!r}")

        n_rows = int(A.attrs["MATLAB_sparse"])
        ir, jc = A["ir"][()], A["jc"][()]
        nnz = len(ir)
        if "data" in A:
            values = A["data"][()]
            # Complex matrices are stored as a compound of real and imag
            if values.dtype.names is not None:
                values = values["real"] + 1j * values["imag"]
        else:  # pattern matrix: no values
            values = np.ones(nnz)

    # MATLAB stores the indices as uint64: use int32 when they fit, for
    # memory and speed
    index_dtype = np.int32 if max(nnz, n_rows) < 2**31 else np.int64
    shape = (n_rows, len(jc) - 1)
    A = sp.csc_matrix(
        (values, ir.astype(index_dtype), jc.astype(index_dtype)), shape=shape
    )
    return A.tocsr()
