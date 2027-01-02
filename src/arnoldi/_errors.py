class ArnoldiError(RuntimeError):
    """ Base class for the errors raised by the eigensolvers of this package.
    """


class HasNotConverged(ArnoldiError):
    """ partial_schur did not converge within max_restarts.

    Attributes
    ----------
    result : PartialSchurResult
        Result class containing the converged Schur form.
    """
    def __init__(self, message, result):
        super().__init__(message)
        self.result = result

    def __reduce__(self):
        # For pickling, e.g. when raised in a worker process
        return type(self), (str(self), self.result)


class ArnoldiBreakdownError(ArnoldiError):
    """ The Arnoldi basis could not be extended after a breakdown.

    After a breakdown (the Krylov space is an invariant subspace), no random
    vector with a component orthogonal to the current basis could be found.
    This is ARPACK's error -9999 ("Could not build an Arnoldi factorization").
    """
