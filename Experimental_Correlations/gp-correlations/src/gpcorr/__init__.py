"""gpcorr: infer how much of a published experimental uncertainty is correlated.

Quick start
-----------
>>> import gpcorr
>>> res = gpcorr.infer_r(x, y, sigma)          # one observable vs a smooth variable
>>> print(res.summary())
>>> Sigma = res.covariance(shape="rbf")        # covariance for your likelihood
>>> cal = gpcorr.calibrate(res)                # closure tests: how far to trust r_hat
"""
from .core import infer_r, RHatResult
from .covariance import correlation_matrix, build_covariance, block_covariance, covariance_variants
from .closure import simulate, closure_test, calibrate, CalibrationResult
from .io import read_hepdata_csv, rounding_sigma

__version__ = "0.1.0"
__all__ = ["infer_r", "RHatResult", "correlation_matrix", "build_covariance", "block_covariance",
           "covariance_variants", "simulate", "closure_test", "calibrate", "CalibrationResult",
           "read_hepdata_csv", "rounding_sigma"]
