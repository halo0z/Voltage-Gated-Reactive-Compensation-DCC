import numpy as np


class VoltVarWattDroop(object):
    """Local Volt/Var-Watt droop used by the deterministic hybrid baseline."""

    def __init__(
        self,
        v_min=0.95,
        v_aq=1.0,
        v_tq=1.0,
        v_max=1.05,
        q_limit_ratio=1.0,
        p_eps=1e-6,
        eps=1e-9,
    ):
        self.v_min = float(v_min)
        self.v_aq = float(v_aq)
        self.v_tq = float(v_tq)
        self.v_max = float(v_max)
        self.q_limit_ratio = float(q_limit_ratio)
        self.p_eps = float(p_eps)
        self.eps = float(eps)
        if not (self.v_min <= self.v_aq <= self.v_tq <= self.v_max):
            raise ValueError("Expected v_min <= v_aq <= v_tq <= v_max.")

    def compute(self, voltage, p_mppt, s_max, v_tp):
        voltage = np.asarray(voltage, dtype=float)
        p_mppt = np.asarray(p_mppt, dtype=float)
        s_max = np.asarray(s_max, dtype=float)
        v_tp = np.asarray(v_tp, dtype=float)

        p_actual = p_mppt.copy()
        active_mask = p_mppt > self.p_eps
        q_max = self.q_limit_ratio * np.sqrt(np.maximum(s_max**2 - p_mppt**2, 0.0))
        q_max[~active_mask] = 0.0
        q_mvar = np.zeros_like(p_mppt, dtype=float)
        segments = []

        for i, v in enumerate(voltage):
            if not active_mask[i]:
                p_actual[i] = 0.0
                q_mvar[i] = 0.0
                segments.append("inactive")
                continue
            vtp = float(np.clip(v_tp[i], self.v_tq, self.v_max))
            if v < self.v_min:
                p_actual[i] = p_mppt[i]
                q_mvar[i] = q_max[i]
                segments.append("low_support")
            elif v < self.v_aq:
                denom = max(self.v_aq - self.v_min, self.eps)
                p_actual[i] = p_mppt[i]
                q_mvar[i] = q_max[i] * (self.v_aq - v) / denom
                segments.append("var_inject")
            elif v <= self.v_tq:
                p_actual[i] = p_mppt[i]
                q_mvar[i] = 0.0
                segments.append("deadband")
            elif v <= vtp:
                denom = vtp - self.v_tq
                p_actual[i] = p_mppt[i]
                if denom <= self.eps:
                    q_mvar[i] = -q_max[i]
                else:
                    q_mvar[i] = -q_max[i] * (v - self.v_tq) / denom
                segments.append("var_absorb")
            elif v < self.v_max:
                denom = max(self.v_max - vtp, self.eps)
                p_actual[i] = p_mppt[i] * np.clip((self.v_max - v) / denom, 0.0, 1.0)
                q_mvar[i] = -q_max[i]
                segments.append("curtail")
            else:
                p_actual[i] = 0.0
                q_mvar[i] = -q_max[i]
                segments.append("trip")

        q_cap_actual = np.sqrt(np.maximum(s_max**2 - p_actual**2, 0.0))
        q_mvar = np.clip(q_mvar, -q_cap_actual, q_cap_actual)
        p_actual = np.clip(p_actual, 0.0, p_mppt)

        segment_counts = {name: segments.count(name) for name in set(segments)}
        diagnostics = {
            "q_max": q_max,
            "q_cap_actual": q_cap_actual,
            "segment": np.array(segments, dtype=object),
            "segment_counts": segment_counts,
        }
        return p_actual, q_mvar, diagnostics

    def get_metadata(self):
        return {
            "v_min": self.v_min,
            "v_aq": self.v_aq,
            "v_tq": self.v_tq,
            "v_max": self.v_max,
            "q_limit_ratio": self.q_limit_ratio,
            "p_eps": self.p_eps,
        }
