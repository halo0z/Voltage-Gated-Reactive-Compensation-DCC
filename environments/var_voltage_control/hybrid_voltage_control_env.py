import copy
import numbers

import numpy as np
import pandapower as pp
from pandapower import ppException

from .voltage_control_env import VoltageControl
from .controllers.dcc_controller import DCCController
from .controllers.volt_var_watt_droop import VoltVarWattDroop


class HybridVoltageControl(VoltageControl):
    """Hybrid Volt/Var-Watt environment with explicit MPPT and curtailed PV."""

    def __init__(self, kwargs):
        super(HybridVoltageControl, self).__init__(kwargs)
        self.p_eps = getattr(self.args, "p_eps", 1e-6)
        self.curtailment_weight = getattr(self.args, "curtailment_weight", 1.0)
        self.fairness_weight = getattr(self.args, "fairness_weight", 0.1)
        self.reactive_weight = getattr(self.args, "reactive_weight", getattr(self.args, "q_weight", 0.0))
        self.hybrid_line_weight = getattr(self.args, "hybrid_line_weight", 0.0)
        self.over_voltage_weight = float(getattr(self.args, "over_voltage_weight", 0.0))
        self.over_voltage_power = float(getattr(self.args, "over_voltage_power", 1.0))
        self.residual_action_mode = getattr(self.args, "residual_action_mode", "none")
        self.delta_vtp_constraint = getattr(self.args, "delta_vtp_constraint", "symmetric")
        self.rho_v = float(getattr(self.args, "rho_v", 0.0))
        self.rho_q = float(getattr(self.args, "rho_q", 0.0))
        self.vtp_residual_min = float(getattr(self.args, "vtp_residual_min", getattr(self.args, "droop_v_tq", 1.0)))
        self.vtp_residual_max = float(getattr(self.args, "vtp_residual_max", getattr(self.args, "dcc_v_max", self.v_upper)))
        self.residual_action_weight = float(getattr(self.args, "residual_action_weight", 0.0))
        self._reset_residual_controllers()

    def reset(self, reset_time=True):
        obs, state = super(HybridVoltageControl, self).reset(reset_time=reset_time)
        if hasattr(self, "residual_action_mode"):
            self._reset_residual_controllers()
        return obs, state

    def manual_reset(self, day, hour, interval):
        obs, state = super(HybridVoltageControl, self).manual_reset(day=day, hour=hour, interval=interval)
        if hasattr(self, "residual_action_mode"):
            self._reset_residual_controllers()
        return obs, state

    def _reset_residual_controllers(self):
        self.residual_dcc_controller = self.make_default_dcc_controller()
        self.residual_droop_controller = self.make_default_droop_controller()

    def _uses_delta_vtp_residual(self):
        return self.residual_action_mode == "delta_vtp"

    def _uses_delta_q_bias_residual(self):
        return self.residual_action_mode == "delta_q_bias"

    def _uses_residual_dcc(self):
        return self._uses_delta_vtp_residual() or self._uses_delta_q_bias_residual()

    def _scalar_info_for_trainer(self, info):
        scalar_info = {}
        for key, value in info.items():
            if isinstance(value, numbers.Real) and not isinstance(value, bool):
                scalar_info[key] = float(value)
        return scalar_info

    def _map_delta_vtp_action(self, actions, v_tp_dcc):
        raw_action = np.asarray(actions, dtype=float).reshape(-1)
        if raw_action.size != self.n_agents:
            raise ValueError(
                f"delta_vtp residual expects one scalar action per agent; "
                f"got {raw_action.size} actions for {self.n_agents} agents."
            )
        v_tp_dcc = np.asarray(v_tp_dcc, dtype=float).reshape(-1)
        if v_tp_dcc.size != self.n_agents:
            raise ValueError(
                f"delta_vtp residual expects one DCC V_tP value per agent; "
                f"got {v_tp_dcc.size} values for {self.n_agents} agents."
            )
        bounded_action = np.clip(raw_action, -1.0, 1.0)
        constraint = getattr(self, "delta_vtp_constraint", "symmetric")
        if constraint == "symmetric":
            clipped_action = bounded_action
        elif constraint == "raise-only":
            clipped_action = np.clip(bounded_action, 0.0, 1.0)
        elif constraint == "lower-only":
            clipped_action = np.clip(bounded_action, -1.0, 0.0)
        else:
            raise ValueError(
                "Unsupported delta_vtp_constraint: "
                f"{constraint!r}. Expected symmetric, raise-only, or lower-only."
            )
        delta_vtp = self.rho_v * clipped_action
        final_vtp = np.clip(v_tp_dcc + delta_vtp, self.vtp_residual_min, self.vtp_residual_max)
        return raw_action, clipped_action, delta_vtp, final_vtp

    def _map_delta_q_bias_action(self, actions, p_actual, q_before):
        raw_action = np.asarray(actions, dtype=float).reshape(-1)
        if raw_action.size != self.n_agents:
            raise ValueError(
                f"delta_q_bias residual expects one scalar action per agent; "
                f"got {raw_action.size} actions for {self.n_agents} agents."
            )
        p_actual = np.asarray(p_actual, dtype=float).reshape(-1)
        q_before = np.asarray(q_before, dtype=float).reshape(-1)
        if p_actual.size != self.n_agents:
            raise ValueError(
                f"delta_q_bias residual expects one P value per agent; "
                f"got {p_actual.size} values for {self.n_agents} agents."
            )
        if q_before.size != self.n_agents:
            raise ValueError(
                f"delta_q_bias residual expects one Q value per agent; "
                f"got {q_before.size} values for {self.n_agents} agents."
            )

        clipped_action = np.clip(raw_action, -1.0, 1.0)
        q_cap = np.sqrt(np.maximum(self.s_max**2 - p_actual**2, 0.0))
        delta_q = self.rho_q * q_cap * clipped_action
        q_final = np.clip(q_before + delta_q, -q_cap, q_cap)
        return raw_action, clipped_action, q_cap, delta_q, q_final

    def _enforce_high_voltage_q_absorption(self, voltage, q_mvar):
        voltage = np.asarray(voltage, dtype=float)
        q_mvar = np.asarray(q_mvar, dtype=float).copy()
        args = getattr(self, "args", None)
        v_tq = float(getattr(args, "droop_v_tq", 1.0))
        min_abs_q = float(getattr(args, "high_voltage_q_absorb_eps", 1e-9))
        active_mask = self._get_active_mask()
        high_active_mask = (voltage > v_tq + 1e-9) & active_mask
        q_mvar[high_active_mask] = np.minimum(q_mvar[high_active_mask], -min_abs_q)
        return q_mvar

    def _ensure_hybrid_columns(self):
        for column in ["p_mppt_mw", "p_actual_mw", "curtailment_mw", "f_ratio"]:
            if column not in self.powergrid.sgen.columns:
                self.powergrid.sgen[column] = 0.0

    def _set_demand_and_pv(self, add_noise=True):
        pv = copy.copy(self._get_pv_history()[0, :])
        if add_noise:
            pv += self.pv_std * np.abs(np.random.randn(*pv.shape))

        active_demand = copy.copy(self._get_active_demand_history()[0, :])
        if add_noise:
            active_demand += self.active_demand_std * np.abs(np.random.randn(*active_demand.shape))

        reactive_demand = copy.copy(self._get_reactive_demand_history()[0, :])
        if add_noise:
            reactive_demand += self.reactive_demand_std * np.abs(np.random.randn(*reactive_demand.shape))

        self.p_mppt = np.asarray(pv, dtype=float)
        self.p_actual = self.p_mppt.copy()
        self.curtailment = np.zeros_like(self.p_mppt, dtype=float)
        self.f_ratio = np.ones_like(self.p_mppt, dtype=float)

        self._ensure_hybrid_columns()
        self.powergrid.sgen.loc[:, "p_mw"] = self.p_actual
        self.powergrid.sgen.loc[:, "p_mppt_mw"] = self.p_mppt
        self.powergrid.sgen.loc[:, "p_actual_mw"] = self.p_actual
        self.powergrid.sgen.loc[:, "curtailment_mw"] = self.curtailment
        self.powergrid.sgen.loc[:, "f_ratio"] = self.f_ratio
        self.powergrid.load.loc[:, "p_mw"] = active_demand
        self.powergrid.load.loc[:, "q_mvar"] = reactive_demand

    def _get_pv_bus_voltage(self):
        pv_buses = self.powergrid.sgen["bus"].to_numpy(copy=True)
        return self.powergrid.res_bus.loc[pv_buses, "vm_pu"].to_numpy(dtype=float, copy=True)

    def _get_active_mask(self):
        return self.p_mppt > self.p_eps

    def _safe_f_ratio(self, p_actual=None):
        if p_actual is None:
            p_actual = self.p_actual
        f_ratio = np.ones_like(self.p_mppt, dtype=float)
        active_mask = self._get_active_mask()
        f_ratio[active_mask] = np.clip(p_actual[active_mask] / self.p_mppt[active_mask], 0.0, 1.0)
        return f_ratio

    def _take_hybrid_control(self, p_actual, q_mvar):
        p_actual = np.asarray(p_actual, dtype=float)
        q_mvar = np.asarray(q_mvar, dtype=float)
        p_actual = np.clip(p_actual, 0.0, self.p_mppt)
        q_cap = np.sqrt(np.maximum(self.s_max**2 - p_actual**2, 0.0))
        q_mvar = np.clip(q_mvar, -q_cap, q_cap)

        self.p_actual = p_actual
        self.curtailment = np.maximum(self.p_mppt - self.p_actual, 0.0)
        self.f_ratio = self._safe_f_ratio(self.p_actual)

        self._ensure_hybrid_columns()
        self.powergrid.sgen.loc[:, "p_mw"] = self.p_actual
        self.powergrid.sgen.loc[:, "q_mvar"] = q_mvar
        self.powergrid.sgen.loc[:, "p_actual_mw"] = self.p_actual
        self.powergrid.sgen.loc[:, "curtailment_mw"] = self.curtailment
        self.powergrid.sgen.loc[:, "f_ratio"] = self.f_ratio
        try:
            pp.runpp(self.powergrid, algorithm="nr", numba=False, init="results")
            return True
        except ppException:
            print("The hybrid power flow cannot be solved.")
            print(f"This is the p_mppt: \n{self.p_mppt}")
            print(f"This is the p_actual: \n{self.p_actual}")
            print(f"This is the q: \n{self.powergrid.sgen['q_mvar']}")
            print(f"This is the active demand: \n{self.powergrid.load['p_mw']}")
            print(f"This is the reactive demand: \n{self.powergrid.load['q_mvar']}")
            print(f"This is the res_bus: \n{self.powergrid.res_bus}")
            return False

    def _take_action(self, actions):
        if self._uses_residual_dcc():
            reward, done, info = self.run_residual_dcc_step(actions)
            self._last_residual_step = (reward, done, info)
            return info.get("destroy", 0.0) < 1.0
        if isinstance(actions, dict):
            return self._take_hybrid_control(actions["p_actual"], actions["q_mvar"])
        if isinstance(actions, (tuple, list)) and len(actions) == 2:
            return self._take_hybrid_control(actions[0], actions[1])
        return super(HybridVoltageControl, self)._take_action(actions)

    def step(self, actions, add_noise=True):
        if not self._uses_residual_dcc():
            return super(HybridVoltageControl, self).step(actions, add_noise=add_noise)

        reward, terminated, info = self.run_residual_dcc_step(actions)
        self._set_demand_and_pv(add_noise=add_noise)
        self.steps += 1
        self.sum_rewards += reward
        terminated = terminated or self.steps >= self.episode_limit
        if terminated:
            print(f"Episode terminated at time: {self.steps} with return: {self.sum_rewards:2.4f}.")
        return reward, terminated, self._scalar_info_for_trainer(info)

    def run_residual_dcc_step(self, actions, dcc_controller=None, droop_controller=None, max_iters=None, tol=None):
        if self._uses_delta_q_bias_residual():
            return self._run_delta_q_bias_residual_step(
                actions=actions,
                dcc_controller=dcc_controller,
                droop_controller=droop_controller,
                max_iters=max_iters,
                tol=tol,
            )
        if not self._uses_delta_vtp_residual():
            raise ValueError(f"Unsupported residual_action_mode: {self.residual_action_mode!r}")

        dcc_controller = dcc_controller or self.residual_dcc_controller
        droop_controller = droop_controller or self.residual_droop_controller
        max_iters = getattr(self.args, "dcc_max_iters", 20) if max_iters is None else max_iters
        tol = getattr(self.args, "dcc_tol", 1.0e-4) if tol is None else tol

        last_powergrid = copy.deepcopy(self.powergrid)
        last_p_actual = copy.deepcopy(getattr(self, "p_actual", self.powergrid.sgen["p_mw"].to_numpy(copy=True)))
        last_curtailment = copy.deepcopy(getattr(self, "curtailment", np.zeros_like(last_p_actual)))
        last_f_ratio = copy.deepcopy(getattr(self, "f_ratio", np.ones_like(last_p_actual)))

        raw_action, clipped_action, delta_vtp, v_tp_final = self._map_delta_vtp_action(
            actions, dcc_controller.v_tp
        )

        solvable = self._take_hybrid_control(self.p_mppt, np.zeros_like(self.p_mppt))
        if not solvable:
            self.powergrid = last_powergrid
            self.p_actual = last_p_actual
            self.curtailment = last_curtailment
            self.f_ratio = last_f_ratio
            reward, info = self._calc_reward({})
            info.update(self._residual_diagnostics(raw_action, clipped_action, delta_vtp, dcc_controller.v_tp, v_tp_final))
            info["destroy"] = 1.0
            return reward - 200.0, True, info

        diagnostics = {}
        droop_diagnostics = {}
        converged = False
        old_v_tp_dcc = dcc_controller.v_tp.copy()
        old_v_tp_final = v_tp_final.copy()
        old_voltage = self._get_pv_bus_voltage()

        for i in range(int(max_iters)):
            _, _, _, v_tp_final = self._map_delta_vtp_action(actions, dcc_controller.v_tp)
            voltage = self._get_pv_bus_voltage()
            p_target, q_target, droop_diagnostics = droop_controller.compute(
                voltage=voltage,
                p_mppt=self.p_mppt,
                s_max=self.s_max,
                v_tp=v_tp_final,
            )
            q_now = self.powergrid.sgen["q_mvar"].to_numpy(dtype=float, copy=True)
            p_now = self.powergrid.sgen["p_mw"].to_numpy(dtype=float, copy=True)
            q_gain = getattr(self.args, "droop_control_gain", 0.1)
            p_gain = getattr(self.args, "watt_control_gain", q_gain)
            p_apply = (1.0 - p_gain) * p_now + p_gain * p_target
            q_apply = (1.0 - q_gain) * q_now + q_gain * q_target
            q_apply = self._enforce_high_voltage_q_absorption(voltage, q_apply)
            solvable = self._take_hybrid_control(p_apply, q_apply)
            if not solvable:
                self.powergrid = last_powergrid
                self.p_actual = last_p_actual
                self.curtailment = last_curtailment
                self.f_ratio = last_f_ratio
                reward, info = self._calc_reward({})
                info.update(self._residual_diagnostics(raw_action, clipped_action, delta_vtp, dcc_controller.v_tp, v_tp_final))
                info["destroy"] = 1.0
                return reward - 200.0, True, info

            f_next, active_mask, dcc_diagnostics = dcc_controller.update_from_power(self.p_actual, self.p_mppt)
            v_tp_dcc_delta = float(np.max(np.abs(dcc_controller.v_tp - old_v_tp_dcc)))
            _, _, _, next_v_tp_final = self._map_delta_vtp_action(actions, dcc_controller.v_tp)
            v_tp_final_delta = float(np.max(np.abs(next_v_tp_final - old_v_tp_final)))
            voltage_new = self._get_pv_bus_voltage()
            voltage_delta = float(np.linalg.norm(voltage_new - old_voltage, 2))
            diagnostics = {
                **dcc_diagnostics,
                "dcc_iters": i + 1,
                "dcc_converged": 0.0,
                "max_vtp_delta": v_tp_dcc_delta,
                "max_vtp_final_delta": v_tp_final_delta,
                "voltage_delta": voltage_delta,
                "active_agent_count": int(active_mask.sum()),
                "f_consensus_mean": float(np.mean(f_next[active_mask])) if np.any(active_mask) else 1.0,
            }
            v_tp_final = next_v_tp_final
            if v_tp_dcc_delta < tol and v_tp_final_delta < tol and voltage_delta < tol and i > 0:
                converged = True
                diagnostics["dcc_converged"] = 1.0
                break
            old_v_tp_dcc = dcc_controller.v_tp.copy()
            old_v_tp_final = v_tp_final.copy()
            old_voltage = voltage_new.copy()

        if not converged:
            diagnostics["dcc_converged"] = 0.0

        diagnostics.update(
            self._residual_diagnostics(raw_action, clipped_action, delta_vtp, dcc_controller.v_tp, v_tp_final)
        )
        final_voltage = self._get_pv_bus_voltage()
        final_q = self.powergrid.sgen["q_mvar"].to_numpy(dtype=float, copy=True)
        corrected_q = self._enforce_high_voltage_q_absorption(final_voltage, final_q)
        if np.any(np.abs(corrected_q - final_q) > 1e-12):
            solvable = self._take_hybrid_control(self.p_actual, corrected_q)
            if not solvable:
                self.powergrid = last_powergrid
                self.p_actual = last_p_actual
                self.curtailment = last_curtailment
                self.f_ratio = last_f_ratio
                reward, info = self._calc_reward(diagnostics)
                info["destroy"] = 1.0
                return reward - 200.0, True, info
            diagnostics["high_voltage_q_sign_corrections"] = float(np.sum(np.abs(corrected_q - final_q) > 1e-12))
        else:
            diagnostics["high_voltage_q_sign_corrections"] = 0.0
        reward, info = self._calc_reward(diagnostics)
        info["droop_segment_counts"] = droop_diagnostics.get("segment_counts", {})
        return reward, False, info

    def _run_delta_q_bias_residual_step(self, actions, dcc_controller=None, droop_controller=None, max_iters=None, tol=None):
        dcc_controller = dcc_controller or self.residual_dcc_controller
        droop_controller = droop_controller or self.residual_droop_controller
        max_iters = getattr(self.args, "dcc_max_iters", 20) if max_iters is None else max_iters
        tol = getattr(self.args, "dcc_tol", 1.0e-4) if tol is None else tol

        last_powergrid = copy.deepcopy(self.powergrid)
        last_p_actual = copy.deepcopy(getattr(self, "p_actual", self.powergrid.sgen["p_mw"].to_numpy(copy=True)))
        last_curtailment = copy.deepcopy(getattr(self, "curtailment", np.zeros_like(last_p_actual)))
        last_f_ratio = copy.deepcopy(getattr(self, "f_ratio", np.ones_like(last_p_actual)))

        reward, done, info = self.run_dcc_baseline_step(
            dcc_controller=dcc_controller,
            droop_controller=droop_controller,
            max_iters=max_iters,
            tol=tol,
        )
        info = dict(info)

        p_actual = self.p_actual.copy()
        q_before = self.powergrid.sgen["q_mvar"].to_numpy(dtype=float, copy=True)
        raw_action, clipped_action, q_cap, delta_q, q_final = self._map_delta_q_bias_action(
            actions, p_actual=p_actual, q_before=q_before
        )
        diagnostics = self._delta_q_bias_diagnostics(
            raw_action=raw_action,
            clipped_action=clipped_action,
            q_before=q_before,
            delta_q=delta_q,
            q_final=q_final,
            q_cap=q_cap,
            v_tp_dcc=dcc_controller.v_tp,
            p_actual=p_actual,
        )
        info.update(diagnostics)

        if done or info.get("destroy", 0.0) >= 1.0:
            return reward, done, info

        solvable = self._take_hybrid_control(p_actual, q_final)
        if not solvable:
            self.powergrid = last_powergrid
            self.p_actual = last_p_actual
            self.curtailment = last_curtailment
            self.f_ratio = last_f_ratio
            reward, info = self._calc_reward(info)
            info["destroy"] = 1.0
            return reward - 200.0, True, info

        info.update(self._physical_constraint_diagnostics())
        reward, info = self._calc_reward(info)
        return reward, False, info

    def _residual_diagnostics(self, raw_action, clipped_action, delta_vtp, v_tp_dcc, v_tp_final):
        bounded_action = np.clip(raw_action, -1.0, 1.0)
        clipped_fraction = float(np.mean(np.abs(raw_action - clipped_action) > 1e-12))
        return {
            "residual_action_mode": self.residual_action_mode,
            "delta_vtp_constraint": getattr(self, "delta_vtp_constraint", "symmetric"),
            "raw_residual_action_min": float(np.min(raw_action)),
            "raw_residual_action_max": float(np.max(raw_action)),
            "raw_residual_action_mean": float(np.mean(raw_action)),
            "raw_residual_action_abs_mean": float(np.mean(np.abs(raw_action))),
            "residual_action_min": float(np.min(clipped_action)),
            "residual_action_max": float(np.max(clipped_action)),
            "residual_action_mean": float(np.mean(clipped_action)),
            "residual_action_abs_mean": float(np.mean(np.abs(clipped_action))),
            "residual_action_clipped_fraction": clipped_fraction,
            "residual_action_bound_clipped_fraction": float(np.mean(np.abs(raw_action - bounded_action) > 1e-12)),
            "residual_action_constraint_clipped_fraction": float(
                np.mean(np.abs(bounded_action - clipped_action) > 1e-12)
            ),
            "delta_vtp_min": float(np.min(delta_vtp)),
            "delta_vtp_max": float(np.max(delta_vtp)),
            "delta_vtp_mean": float(np.mean(delta_vtp)),
            "delta_vtp_abs_mean": float(np.mean(np.abs(delta_vtp))),
            "v_tp_dcc_mean": float(np.mean(v_tp_dcc)),
            "v_tp_dcc_min": float(np.min(v_tp_dcc)),
            "v_tp_dcc_max": float(np.max(v_tp_dcc)),
            "v_tp_final_mean": float(np.mean(v_tp_final)),
            "v_tp_final_min": float(np.min(v_tp_final)),
            "v_tp_final_max": float(np.max(v_tp_final)),
            "v_tp_mean": float(np.mean(v_tp_final)),
            "v_tp_min": float(np.min(v_tp_final)),
            "v_tp_max": float(np.max(v_tp_final)),
            "v_tp": np.asarray(v_tp_final, dtype=float).copy(),
        }

    def _delta_q_bias_diagnostics(self, raw_action, clipped_action, q_before, delta_q, q_final, q_cap, v_tp_dcc, p_actual):
        bounded_action = np.clip(raw_action, -1.0, 1.0)
        q_before = np.asarray(q_before, dtype=float).copy()
        delta_q = np.asarray(delta_q, dtype=float).copy()
        q_final = np.asarray(q_final, dtype=float).copy()
        q_cap = np.asarray(q_cap, dtype=float).copy()
        q_residual = q_final - q_before
        q_unclipped = q_before + delta_q
        clipped_fraction = float(np.mean(np.abs(raw_action - clipped_action) > 1e-12))
        q_clip_fraction = float(np.mean(np.abs(q_unclipped - q_final) > 1e-12))
        s_violation = np.maximum(np.asarray(p_actual, dtype=float) ** 2 + q_final**2 - self.s_max**2, 0.0)
        return {
            "residual_action_mode": self.residual_action_mode,
            "raw_residual_action_min": float(np.min(raw_action)),
            "raw_residual_action_max": float(np.max(raw_action)),
            "raw_residual_action_mean": float(np.mean(raw_action)),
            "raw_residual_action_abs_mean": float(np.mean(np.abs(raw_action))),
            "residual_action_min": float(np.min(clipped_action)),
            "residual_action_max": float(np.max(clipped_action)),
            "residual_action_mean": float(np.mean(clipped_action)),
            "residual_action_abs_mean": float(np.mean(np.abs(clipped_action))),
            "residual_action_clipped_fraction": clipped_fraction,
            "residual_action_bound_clipped_fraction": float(np.mean(np.abs(raw_action - bounded_action) > 1e-12)),
            "residual_action_constraint_clipped_fraction": 0.0,
            "rho_q": float(self.rho_q),
            "q_residual_min": float(np.min(q_residual)),
            "q_residual_max": float(np.max(q_residual)),
            "q_residual_mean": float(np.mean(q_residual)),
            "q_residual_abs_mean": float(np.mean(np.abs(q_residual))),
            "delta_q_commanded_min": float(np.min(delta_q)),
            "delta_q_commanded_max": float(np.max(delta_q)),
            "delta_q_commanded_mean": float(np.mean(delta_q)),
            "delta_q_commanded_abs_mean": float(np.mean(np.abs(delta_q))),
            "q_before_residual_mean": float(np.mean(q_before)),
            "q_before_residual_abs_mean": float(np.mean(np.abs(q_before))),
            "q_after_residual_mean": float(np.mean(q_final)),
            "q_after_residual_abs_mean": float(np.mean(np.abs(q_final))),
            "q_residual_clip_fraction": q_clip_fraction,
            "max_physical_constraint_violation": float(np.max(s_violation)) if s_violation.size else 0.0,
            "q_before_residual": q_before,
            "q_after_residual": q_final,
            "q_residual": q_residual,
            "q_physical_cap": q_cap,
            "v_tp_dcc_mean": float(np.mean(v_tp_dcc)),
            "v_tp_dcc_min": float(np.min(v_tp_dcc)),
            "v_tp_dcc_max": float(np.max(v_tp_dcc)),
            "v_tp_final_mean": float(np.mean(v_tp_dcc)),
            "v_tp_final_min": float(np.min(v_tp_dcc)),
            "v_tp_final_max": float(np.max(v_tp_dcc)),
            "v_tp_mean": float(np.mean(v_tp_dcc)),
            "v_tp_min": float(np.min(v_tp_dcc)),
            "v_tp_max": float(np.max(v_tp_dcc)),
            "v_tp": np.asarray(v_tp_dcc, dtype=float).copy(),
        }

    def _physical_constraint_diagnostics(self):
        p_actual = self.p_actual.copy()
        q = self.powergrid.sgen["q_mvar"].to_numpy(dtype=float, copy=True)
        q_cap = np.sqrt(np.maximum(self.s_max**2 - p_actual**2, 0.0))
        s_violation = np.maximum(p_actual**2 + q**2 - self.s_max**2, 0.0)
        q_cap_violation = np.maximum(np.abs(q) - q_cap, 0.0)
        return {
            "max_physical_constraint_violation": float(np.max(s_violation)) if s_violation.size else 0.0,
            "max_q_cap_violation": float(np.max(q_cap_violation)) if q_cap_violation.size else 0.0,
            "max_p_actual_minus_p_mppt": float(np.max(p_actual - self.p_mppt)) if p_actual.size else 0.0,
        }

    def run_dcc_baseline_step(self, dcc_controller, droop_controller, max_iters=20, tol=1e-4):
        last_powergrid = copy.deepcopy(self.powergrid)
        last_p_actual = copy.deepcopy(getattr(self, "p_actual", self.powergrid.sgen["p_mw"].to_numpy(copy=True)))
        last_curtailment = copy.deepcopy(getattr(self, "curtailment", np.zeros_like(last_p_actual)))
        last_f_ratio = copy.deepcopy(getattr(self, "f_ratio", np.ones_like(last_p_actual)))

        solvable = self._take_hybrid_control(self.p_mppt, np.zeros_like(self.p_mppt))
        if not solvable:
            self.powergrid = last_powergrid
            self.p_actual = last_p_actual
            self.curtailment = last_curtailment
            self.f_ratio = last_f_ratio
            reward, info = self._calc_reward({})
            info["destroy"] = 1.0
            return reward - 200.0, True, info

        diagnostics = {}
        converged = False
        old_v_tp = dcc_controller.v_tp.copy()
        old_voltage = self._get_pv_bus_voltage()
        droop_diagnostics = {}
        for i in range(int(max_iters)):
            voltage = self._get_pv_bus_voltage()
            p_actual, q_mvar, droop_diagnostics = droop_controller.compute(
                voltage=voltage,
                p_mppt=self.p_mppt,
                s_max=self.s_max,
                v_tp=dcc_controller.v_tp,
            )
            q_now = self.powergrid.sgen["q_mvar"].to_numpy(dtype=float, copy=True)
            p_now = self.powergrid.sgen["p_mw"].to_numpy(dtype=float, copy=True)
            q_gain = getattr(self.args, "droop_control_gain", 0.1)
            p_gain = getattr(self.args, "watt_control_gain", q_gain)
            p_apply = (1.0 - p_gain) * p_now + p_gain * p_actual
            q_apply = (1.0 - q_gain) * q_now + q_gain * q_mvar
            solvable = self._take_hybrid_control(p_apply, q_apply)
            if not solvable:
                self.powergrid = last_powergrid
                self.p_actual = last_p_actual
                self.curtailment = last_curtailment
                self.f_ratio = last_f_ratio
                reward, info = self._calc_reward({})
                info["destroy"] = 1.0
                return reward - 200.0, True, info

            f_next, active_mask, dcc_diagnostics = dcc_controller.update_from_power(self.p_actual, self.p_mppt)
            v_tp_delta = float(np.max(np.abs(dcc_controller.v_tp - old_v_tp)))
            voltage_new = self._get_pv_bus_voltage()
            voltage_delta = float(np.linalg.norm(voltage_new - old_voltage, 2))
            diagnostics = {
                **dcc_diagnostics,
                "dcc_iters": i + 1,
                "dcc_converged": 0.0,
                "max_vtp_delta": v_tp_delta,
                "voltage_delta": voltage_delta,
                "active_agent_count": int(active_mask.sum()),
                "f_consensus_mean": float(np.mean(f_next[active_mask])) if np.any(active_mask) else 1.0,
            }
            if v_tp_delta < tol and voltage_delta < tol and i > 0:
                converged = True
                diagnostics["dcc_converged"] = 1.0
                break
            old_v_tp = dcc_controller.v_tp.copy()
            old_voltage = voltage_new.copy()

        if not converged:
            diagnostics["dcc_converged"] = 0.0

        reward, info = self._calc_reward(diagnostics)
        info["v_tp_mean"] = float(np.mean(dcc_controller.v_tp))
        info["v_tp_min"] = float(np.min(dcc_controller.v_tp))
        info["v_tp_max"] = float(np.max(dcc_controller.v_tp))
        info["droop_segment_counts"] = droop_diagnostics.get("segment_counts", {})
        return reward, False, info

    def _calc_reward(self, info=None):
        if info is None:
            info = {}

        v = self.powergrid.res_bus["vm_pu"].sort_index().to_numpy(copy=True)
        percent_of_v_out_of_control = (np.sum(v < self.v_lower) + np.sum(v > self.v_upper)) / v.shape[0]
        info["percentage_of_v_out_of_control"] = percent_of_v_out_of_control
        info["percentage_of_lower_than_lower_v"] = np.sum(v < self.v_lower) / v.shape[0]
        info["percentage_of_higher_than_upper_v"] = np.sum(v > self.v_upper) / v.shape[0]
        info["totally_controllable_ratio"] = 0.0 if percent_of_v_out_of_control > 1e-3 else 1.0

        v_ref = 0.5 * (self.v_lower + self.v_upper)
        info["average_voltage_deviation"] = np.mean(np.abs(v - v_ref))
        info["average_voltage"] = np.mean(v)
        info["max_voltage_drop_deviation"] = np.max((v < self.v_lower) * (self.v_lower - v))
        info["max_voltage_rise_deviation"] = np.max((v > self.v_upper) * (v - self.v_upper))

        line_loss = np.sum(self.powergrid.res_line["pl_mw"])
        avg_line_loss = np.mean(self.powergrid.res_line["pl_mw"])
        info["total_line_loss"] = line_loss
        info["line_loss"] = float(line_loss)
        info["avg_line_loss"] = float(avg_line_loss)

        q = self.powergrid.sgen["q_mvar"].to_numpy(dtype=float, copy=True)
        q_loss = np.mean(np.abs(q))
        info["q_loss"] = q_loss

        active_mask = self._get_active_mask()
        f_ratio = self._safe_f_ratio()
        curtailment_ratio = np.zeros_like(self.curtailment, dtype=float)
        curtailment_ratio[active_mask] = self.curtailment[active_mask] / self.p_mppt[active_mask]
        if np.any(active_mask):
            active_f = f_ratio[active_mask]
            fairness_loss = float(np.var(active_f)) if active_f.size > 1 else 0.0
            jain_fairness = float((np.sum(active_f) ** 2) / (active_f.size * np.sum(active_f**2) + 1e-12))
            curtailment_loss = float(np.mean(curtailment_ratio[active_mask]))
        else:
            fairness_loss = 0.0
            jain_fairness = 1.0
            curtailment_loss = 0.0

        q_cap_actual = np.sqrt(np.maximum(self.s_max**2 - self.p_actual**2, 0.0))
        q_utilization = np.divide(np.abs(q), q_cap_actual + 1e-12)

        info["p_mppt_total"] = float(np.sum(self.p_mppt))
        info["p_actual_total"] = float(np.sum(self.p_actual))
        info["curtailment_total"] = float(np.sum(self.curtailment))
        info["curtailment_ratio_mean"] = curtailment_loss
        info["curtailment_loss"] = curtailment_loss
        info["fairness_loss"] = fairness_loss
        info["jain_fairness"] = jain_fairness
        info["q_utilization_mean"] = float(np.mean(q_utilization))
        info["active_pv_count"] = int(active_mask.sum())

        over_voltage_violation = np.maximum(v - self.v_upper, 0.0)
        over_voltage_loss = float(np.mean(over_voltage_violation ** self.over_voltage_power))
        voltage_loss = float(np.mean(self.voltage_barrier.step(v)) * self.voltage_weight)
        active_curtailment_cost = curtailment_loss * self.curtailment_weight
        fairness_penalty = fairness_loss * self.fairness_weight
        reactive_usage_cost = q_loss * self.reactive_weight
        line_loss_cost = avg_line_loss * self.hybrid_line_weight
        residual_control_abs = float(info.get("delta_vtp_abs_mean", info.get("q_residual_abs_mean", 0.0)))
        residual_action_cost = residual_control_abs * self.residual_action_weight
        over_voltage_cost = over_voltage_loss * self.over_voltage_weight
        loss = (
            voltage_loss
            + over_voltage_cost
            + active_curtailment_cost
            + fairness_penalty
            + reactive_usage_cost
            + line_loss_cost
            + residual_action_cost
        )

        info["voltage_loss"] = voltage_loss
        info["over_voltage_loss"] = over_voltage_loss
        info["over_voltage_cost"] = over_voltage_cost
        info["over_voltage_max_violation"] = float(np.max(over_voltage_violation))
        info["active_curtailment_cost"] = active_curtailment_cost
        info["fairness_penalty"] = fairness_penalty
        info["reactive_usage_cost"] = reactive_usage_cost
        info["line_loss_cost"] = line_loss_cost
        info["residual_action_cost"] = residual_action_cost
        info["destroy"] = 0.0
        return -loss, info

    def _get_sgen_p_mppt(self):
        return self.p_mppt.copy()

    def _get_sgen_p_actual(self):
        return self.p_actual.copy()

    def _get_sgen_curtailment(self):
        return self.curtailment.copy()

    def _get_sgen_f_ratio(self):
        return self.f_ratio.copy()

    def make_default_dcc_controller(self):
        return DCCController(
            n_agents=self.get_num_of_agents(),
            v_max=getattr(self.args, "dcc_v_max", self.v_upper),
            graph_type=getattr(self.args, "dcc_graph_type", "ring"),
            edges=getattr(self.args, "dcc_edges", None),
            dropout_prob=getattr(self.args, "dcc_dropout_prob", 0.0),
            seed=getattr(self.args, "seed", 0),
            p_eps=getattr(self.args, "p_eps", 1e-6),
        )

    def make_default_droop_controller(self):
        return VoltVarWattDroop(
            v_min=getattr(self.args, "droop_v_min", self.v_lower),
            v_aq=getattr(self.args, "droop_v_aq", 1.0),
            v_tq=getattr(self.args, "droop_v_tq", 1.0),
            v_max=getattr(self.args, "droop_v_max", self.v_upper),
            q_limit_ratio=getattr(self.args, "droop_q_limit_ratio", 1.0),
            p_eps=getattr(self.args, "p_eps", 1e-6),
        )
