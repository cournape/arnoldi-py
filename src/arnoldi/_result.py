import dataclasses

import numpy as np


@dataclasses.dataclass(eq=False)
class PartialSchurResult:
    """ Result class containing the converged Schur form A Q ~= Q T.

    Attributes
    ----------
    Q : ndarray of shape (n, n_converged)
        Schur vectors.
    T : ndarray of shape (n_converged, n_converged)
        Schur form, most wanted eigenvalues first.
    n_converged : int
        Number of converged Schur vectors in the result, at most nev (nev + 1
        for a conjugate pair). More may have converged during the solve.
    nev : int
        Number of requested eigenvalues.
    n_restarts : int
        Number of restarts.
    n_matvecs : int
        Number of products with A.
    """
    Q: np.ndarray
    T: np.ndarray
    n_converged: int
    nev: int
    n_restarts: int
    n_matvecs: int

    @property
    def has_converged(self):
        """ True if all the requested eigenvalues have converged. """
        return self.n_converged >= self.nev

    def extract_eigenpairs(self):
        """ Eigenpairs of the converged Schur form.

        Returns
        -------
        eigenvalues : ndarray of shape (n_converged,)
        eigenvectors : ndarray of shape (n, n_converged)
        """
        # FIXME: LAPACK does not guarantee that eig returns the eigenvalues in
        # the order of T (most wanted first), although it does in practice
        eigenvalues, S = np.linalg.eig(self.T)
        complex_dtype = np.result_type(self.T.dtype, 1j)
        return (
            eigenvalues.astype(complex_dtype),
            (self.Q @ S).astype(complex_dtype),
        )

