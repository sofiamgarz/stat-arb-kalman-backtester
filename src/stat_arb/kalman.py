from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class KalmanEstimate:
    betas: np.ndarray         # Filtered hedge ratios beta_t
    alphas: np.ndarray        # Filtered intercepts alpha_t
    innovations: np.ndarray   # Strictly causal one-step prediction errors e_t
    z_scores: np.ndarray      # Online standardized innovations e_t / sqrt(S_t)


def run_kalman_hedge_filter(
    x: np.ndarray,
    y: np.ndarray,
    delta: float = 5e-6,
    obs_var: float = 0.5,
) -> KalmanEstimate:
    """Strictly causal linear Gaussian Kalman Filter for dynamic pair hedge ratio.

    State: theta_t = [beta_t, alpha_t]^T, theta_t = theta_{t-1} + w_t, w_t ~ N(0, Q)
    Observation: y_t = [x_t, 1] theta_t + v_t, v_t ~ N(0, R)
    """
    n = len(x)
    q_cov = np.diag([delta, delta * 10.0])

    theta = np.zeros(2, dtype=np.float64)
    p_cov = np.eye(2, dtype=np.float64) * 10.0

    betas = np.empty(n, dtype=np.float64)
    alphas = np.empty(n, dtype=np.float64)
    innovations = np.empty(n, dtype=np.float64)
    z_scores = np.empty(n, dtype=np.float64)

    for t in range(n):
        h_vec = np.array([x[t], 1.0], dtype=np.float64)

        # Predict step (strictly prior to observing y[t])
        p_pred = p_cov + q_cov
        y_hat = float(h_vec @ theta)
        innov = float(y[t] - y_hat)
        s_var = float(h_vec @ p_pred @ h_vec + obs_var)
        z = innov / np.sqrt(max(s_var, 1e-12))

        innovations[t] = innov
        z_scores[t] = z

        # Measurement update step
        k_gain = (p_pred @ h_vec) / s_var
        theta = theta + k_gain * innov
        p_cov = p_pred - np.outer(k_gain, h_vec) @ p_pred

        betas[t] = theta[0]
        alphas[t] = theta[1]

    return KalmanEstimate(betas=betas, alphas=alphas, innovations=innovations, z_scores=z_scores)
