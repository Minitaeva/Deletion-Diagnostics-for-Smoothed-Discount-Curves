"""Counterfactual band-deletion diagnostics for Tikhonov-regularised discount curves.

Modules
-------
grid        knot grid, interpolation loadings, second-difference penalty
calendar    coupon calendar and accrued interest
design      cash-flow design matrix for a cross-section of bonds
estimators  Tikhonov fit and LOOCV choice of the smoothing parameter
deletion    downdate identities, information-loss factor, shift certificates
legacy      frozen October-2026 snapshot used as regression reference
"""

__version__ = "0.1.0"
