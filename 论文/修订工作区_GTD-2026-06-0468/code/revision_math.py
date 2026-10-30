"""Pure numerical helpers; no network import or local power-flow execution."""
from __future__ import annotations

import math
import numpy as np


def capability(s, p):
    s, p = np.asarray(s, float), np.asarray(p, float)
    if np.any(p > s + 1e-10) or np.any(p < -1e-10):
        raise ValueError("Active power must be within the fixed inverter rating")
    return np.sqrt(np.maximum(s * s - p * p, 0.0))


def gated_action(v, p, q_dcc, s, k=1.0, margin=0.05, beta_max=0.2, upper=1.05):
    if margin <= 0 or k < 0 or not 0 <= beta_max <= 1:
        raise ValueError("Invalid gating parameters")
    q_cap = capability(s, p)
    beta = np.clip(k * np.maximum(np.asarray(v) - upper, 0.0) / margin, 0.0, beta_max)
    command = np.asarray(q_dcc) - beta * q_cap
    final = np.clip(command, -q_cap, q_cap)
    return final, beta, q_cap, command


def conventional_volt_var(v, p, s, lower=0.95, dead_low=0.99, dead_high=1.01, upper=1.05):
    """Four-point local Volt/Var, fixed P, complete instantaneous Q capability."""
    v = np.asarray(v)
    if not lower < dead_low <= dead_high < upper:
        raise ValueError("Invalid Volt/Var breakpoints")
    q_cap = capability(s, p)
    ratio = np.zeros_like(v, dtype=float)
    ratio[v < dead_low] = np.clip((dead_low - v[v < dead_low]) / (dead_low - lower), 0, 1)
    ratio[v > dead_high] = -np.clip((v[v > dead_high] - dead_high) / (upper - dead_high), 0, 1)
    return q_cap * ratio


def perturbed_mppt(p, s, multiplier, sigma, rng):
    if multiplier < 0 or sigma < 0:
        raise ValueError("Invalid PV perturbation")
    available = np.asarray(p, float) * multiplier
    if sigma:
        available = available * np.maximum(1 + sigma * rng.standard_normal(available.shape), 0)
    feasible = np.minimum(available, np.asarray(s))
    return feasible, np.maximum(available - feasible, 0), available


def delayed_consensus(f, stale_f, weights, active):
    """Current local f_i plus stale neighbour f_j; synchronous round semantics."""
    f, stale_f, weights = np.asarray(f), np.asarray(stale_f), np.asarray(weights)
    active = np.asarray(active, bool)
    nxt = f + np.sum(weights * (stale_f[None, :] - f[:, None]), axis=1)
    nxt = np.clip(nxt, 0, 1)
    nxt[~active] = 1
    return nxt


def mean_t_ci(values):
    """Mean, sample SD and two-sided Student t CI; n=1 has no CI."""
    vals = np.asarray(values, float)
    if not np.all(np.isfinite(vals)):
        raise ValueError("A CI cannot silently discard missing observations")
    n = len(vals)
    if not n:
        return {"n": 0, "mean": None, "sd": None, "ci_low": None, "ci_high": None}
    mean = float(np.mean(vals))
    if n == 1:
        return {"n": 1, "mean": mean, "sd": None, "ci_low": None, "ci_high": None}
    sd = float(np.std(vals, ddof=1))
    # Standard two-sided 95% Student-t quantiles for the planned n<=31.
    # The small table permits preprocessing/unit tests without SciPy; larger
    # samples use the server's SciPy rather than a normal approximation.
    quantiles = [None, 12.7062047364, 4.3026527297, 3.1824463053, 2.7764451052,
                 2.5705818356, 2.4469118511, 2.3646242516, 2.3060041352,
                 2.2621571629, 2.2281388520, 2.2009851601, 2.1788128297,
                 2.1603686565, 2.1447866879, 2.1314495456, 2.1199052992,
                 2.1098155778, 2.1009220402, 2.0930240544, 2.0859634473,
                 2.0796138447, 2.0738730679, 2.0686576104, 2.0638985616,
                 2.0595385528, 2.0555294386, 2.0518305165, 2.0484071418,
                 2.0452296421, 2.0422724563]
    if n - 1 < len(quantiles):
        critical = quantiles[n - 1]
    else:
        from scipy.stats import t
        critical = float(t.ppf(0.975, n - 1))
    half = critical * sd / math.sqrt(n)
    return {"n": n, "mean": mean, "sd": sd, "ci_low": mean - half, "ci_high": mean + half}


def switching_diagnostics(beta, previous_beta, previous_delta, eps=1e-9):
    """Descriptive 3-minute command switching; not physical high-frequency chatter."""
    beta = np.asarray(beta)
    if previous_beta is None:
        return {"gate_switches": 0, "beta_total_variation": 0.0, "beta_reversals": 0}, np.zeros_like(beta)
    delta = beta - np.asarray(previous_beta)
    reversals = 0 if previous_delta is None else int(np.sum((delta * previous_delta < 0) & (np.abs(delta) > eps) & (np.abs(previous_delta) > eps)))
    return {
        "gate_switches": int(np.sum((beta > eps) != (np.asarray(previous_beta) > eps))),
        "beta_total_variation": float(np.sum(np.abs(delta))),
        "beta_reversals": reversals,
    }, delta
