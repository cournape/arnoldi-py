class ArnoldiError(RuntimeError):
    """ Base class for the errors raised by the eigensolvers of this package.
    """


class ArnoldiBreakdownError(ArnoldiError):
    """ The Arnoldi basis could not be extended after a breakdown.

    After a breakdown (the Krylov space is an invariant subspace), no random
    vector with a component orthogonal to the current basis could be found.
    This is ARPACK's error -9999 ("Could not build an Arnoldi factorization").
    """
