"""Tools for describing fNIRS data with general linear models."""

import optopro._cedalion.models.glm.design_matrix
from optopro import _cedalion as cedalion

from .basis_functions import TemporalBasisFunction, GaussianKernels, Gamma, DiracDelta
#from .design_matrix import hrf_regressors
from .solve import fit, predict
