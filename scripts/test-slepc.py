import petsc4py
import slepc4py

petsc4py.init()
slepc4py.init()
from petsc4py import PETSc
from slepc4py import SLEPc

eps = SLEPc.EPS().create()
print("petsc4py:", petsc4py.__version__)
print("slepc4py:", slepc4py.__version__)
print(f"Supported dtype is {PETSc.ScalarType}")
print("SLEPc EPS created OK")
eps.destroy()
