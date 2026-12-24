"""
Risk Calibrator definition for model probability mapping.
"""

import numpy as np

class RiskCalibrator:
    def __init__(self, method: str, calibrator):
        self.method = method
        self.calibrator = calibrator

    def predict(self, p_uncal: np.ndarray) -> np.ndarray:
        p_clipped = np.clip(np.asarray(p_uncal, dtype=float), 1e-7, 1.0 - 1e-7)
        if self.method == "sigmoid":
            return self.calibrator.predict_proba(p_clipped.reshape(-1, 1))[:, 1]
        elif self.method == "isotonic":
            return np.clip(self.calibrator.predict(p_clipped), 0.0, 1.0)
        return p_clipped
