
from __future__ import annotations
import numpy as np
from typing import Tuple

def clamp01(x: float, hi: float = 0.999999999) -> float:
    return min(max(float(x), 0.0), hi)

class DistributionProperties:
    """Standalone replacement for Dyssol distribution utilities used in the C++ code."""
    def __init__(self, grid):
        self.grid = grid

    def Sum(self, x2d) -> float:
        return float(np.sum(np.asarray(x2d, dtype=float)))

    def Normalize(self, x2d, allow_negative: bool = False):
        x = np.asarray(x2d, dtype=float)
        if not allow_negative:
            x = np.maximum(x, 0.0)
        s = float(np.sum(x))
        if s <= 0:
            return x
        return x / s

    def MeanOverallSolvMassFraction(self, x2d) -> float:
        x = np.asarray(x2d, dtype=float)
        w = np.asarray(self.grid.SolventClasses, dtype=float)[None, :]
        s = float(np.sum(x))
        return float(np.sum(x * w) / s) if s > 0 else 0.0

    def PSD(self, x2d):
        x = np.asarray(x2d, dtype=float)
        psd = np.sum(x, axis=1)
        s = float(np.sum(psd))
        if s > 0:
            psd = psd / s

        if getattr(self.grid, "smoothing_options", None) is not None and self.grid.smoothing_options.name == "MovingAverage":
            psd2 = np.zeros_like(psd)
            if psd.size >= 2:
                psd2[0] = 0.5 * (psd[0] + psd[1])
                psd2[-1] = 0.5 * (psd[-1] + psd[-2])
                if psd.size > 2:
                    psd2[1:-1] = (psd[:-2] + psd[1:-1] + psd[2:]) / 3.0
                psd = psd2 / np.sum(psd2)
        return psd

    def _cdf_from_psd(self, psd: np.ndarray):
        cdf = np.cumsum(psd)
        if cdf[-1] > 0:
            cdf = cdf / cdf[-1]
        return cdf

    def Dx(self, x2d, q: float) -> float:
        """Compute D10/D50/D90 using PSD mass-fraction over SizeClasses (mean)."""
        psd = self.PSD(x2d)
        cdf = self._cdf_from_psd(psd)
        d = np.asarray(self.grid.SizeClasses, dtype=float)
        # interpolate q in cdf
        return float(np.interp(q, cdf, d))

    def D10(self, x2d) -> float: return self.Dx(x2d, 0.10)
    def D50(self, x2d) -> float: return self.Dx(x2d, 0.50)
    def D90(self, x2d) -> float: return self.Dx(x2d, 0.90)
