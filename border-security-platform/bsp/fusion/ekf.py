"""Extended Kalman filter, constant-velocity model with piecewise-white acceleration noise."""
from __future__ import annotations
from typing import Tuple

import numpy as np

from .models import MeasModel

Q_H = 5.0   # horizontal accel sigma (m/s^2). Swept 3/5/8 on 4 tuning + 4 held-out seeds: 5 best (3 = overconfident on
            # the hostile's 22->3 m/s decel into the drop; 8 degrades the RF/C-UAS-only target). Covers bird meander too.
Q_V = 1.0   # vertical


def predict(x: np.ndarray, P: np.ndarray, dt: float, qh: float = Q_H, qv: float = Q_V) -> Tuple[np.ndarray, np.ndarray]:
    if dt <= 0:
        return x, P
    F = np.eye(6)
    F[0, 3] = F[1, 4] = F[2, 5] = dt
    Q = np.zeros((6, 6))
    for i, q in ((0, qh), (1, qh), (2, qv)):
        Q[i, i] = q * q * dt ** 4 / 4
        Q[i, i + 3] = Q[i + 3, i] = q * q * dt ** 3 / 2
        Q[i + 3, i + 3] = q * q * dt ** 2
    return F @ x, F @ P @ F.T + Q


def innovation(x: np.ndarray, P: np.ndarray, model: MeasModel):
    """(y, S, H, d2, nll): residual, innovation covariance, Jacobian, Mahalanobis^2, normalised neg-log-likelihood."""
    y, H = model.residual(x)
    S = H @ P @ H.T + model.R
    Sinv = np.linalg.inv(S)
    d2 = float(y @ Sinv @ y)
    sign, logdet = np.linalg.slogdet(S)
    return y, S, H, d2, d2 + logdet


def update(x: np.ndarray, P: np.ndarray, model: MeasModel) -> Tuple[np.ndarray, np.ndarray, float]:
    y, S, H, d2, _ = innovation(x, P, model)
    K = P @ H.T @ np.linalg.inv(S)
    x2 = x + K @ y
    I_KH = np.eye(6) - K @ H
    P2 = I_KH @ P @ I_KH.T + K @ model.R @ K.T          # Joseph form: stays symmetric positive-definite
    return x2, 0.5 * (P2 + P2.T), d2
