from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GatedDeltaQResult:
    delta_q: np.ndarray
    q_final: np.ndarray
    q_unclipped: np.ndarray
    beta_eff: np.ndarray
    high_voltage_agent_count: int
    q_clip_fraction: float


class GatedDeltaQCompensator(object):
    """Deterministic high-voltage-gated reactive-power compensation."""

    VALID_MODES = ("none", "hv_absorb_beta", "voltage_proportional")

    def __init__(
        self,
        mode="none",
        beta=0.0,
        k=1.0,
        beta_max=0.2,
        voltage_margin=0.05,
        v_upper=1.05,
        eps=1e-12,
    ):
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported gated delta-q mode: {mode!r}.")
        self.mode = mode
        self.beta = float(beta)
        self.k = float(k)
        self.beta_max = float(beta_max)
        self.voltage_margin = float(voltage_margin)
        self.v_upper = float(v_upper)
        self.eps = float(eps)
        if self.voltage_margin <= 0.0:
            raise ValueError("voltage_margin must be positive.")

    def compute(self, voltage, q_dcc, q_physical_cap, active_mask=None):
        voltage = np.asarray(voltage, dtype=float).reshape(-1)
        q_dcc = np.asarray(q_dcc, dtype=float).reshape(-1)
        q_physical_cap = np.asarray(q_physical_cap, dtype=float).reshape(-1)
        if not (voltage.size == q_dcc.size == q_physical_cap.size):
            raise ValueError(
                "voltage, q_dcc, and q_physical_cap must have one value per agent; "
                f"got {voltage.size}, {q_dcc.size}, and {q_physical_cap.size}."
            )
        if active_mask is None:
            active_mask = np.ones_like(voltage, dtype=bool)
        else:
            active_mask = np.asarray(active_mask, dtype=bool).reshape(-1)
        if active_mask.size != voltage.size:
            raise ValueError(
                "active_mask must have one value per agent; "
                f"got {active_mask.size} values for {voltage.size} agents."
            )

        q_cap = np.maximum(q_physical_cap, 0.0)
        beta_eff = np.zeros_like(q_cap, dtype=float)
        high_mask = (voltage > self.v_upper + self.eps) & active_mask

        if self.mode == "hv_absorb_beta":
            beta_eff[high_mask] = np.clip(self.beta, 0.0, 1.0)
        elif self.mode == "voltage_proportional":
            over = np.maximum(voltage - self.v_upper, 0.0)
            beta_eff[active_mask] = np.clip(
                self.k * over[active_mask] / self.voltage_margin,
                0.0,
                self.beta_max,
            )
        elif self.mode != "none":
            raise ValueError(f"Unsupported gated delta-q mode: {self.mode!r}.")

        delta_q = -beta_eff * q_cap
        q_unclipped = q_dcc + delta_q
        q_final = np.clip(q_unclipped, -q_cap, q_cap)
        return GatedDeltaQResult(
            delta_q=delta_q,
            q_final=q_final,
            q_unclipped=q_unclipped,
            beta_eff=beta_eff,
            high_voltage_agent_count=int(np.sum(high_mask)),
            q_clip_fraction=float(np.mean(np.abs(q_unclipped - q_final) > self.eps)),
        )

    def get_metadata(self):
        return {
            "mode": self.mode,
            "beta": self.beta,
            "k": self.k,
            "beta_max": self.beta_max,
            "voltage_margin": self.voltage_margin,
            "v_upper": self.v_upper,
        }
