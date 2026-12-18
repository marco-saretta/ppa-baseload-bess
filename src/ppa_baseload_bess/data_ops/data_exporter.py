import json
import logging
from pathlib import Path

import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB

log = logging.getLogger(__name__)

# Gurobi status code -> name, for the statuses this model can end with
STATUS_NAMES = {
    GRB.OPTIMAL: "OPTIMAL",
    GRB.INFEASIBLE: "INFEASIBLE",
    GRB.INF_OR_UNBD: "INF_OR_UNBD",
    GRB.UNBOUNDED: "UNBOUNDED",
    GRB.TIME_LIMIT: "TIME_LIMIT",
    GRB.SUBOPTIMAL: "SUBOPTIMAL",
}

# Gurobi variable name -> name in the output files; every other variable is only lowercased.
# Suffix _g: the generator (PV + battery), _l: the load (buyer).
NAMES = {
    "S": "strike_price",  # EUR/MWh
    "M": "baseload_volume",  # MW
    "u_G": "utility_g",  # mean-CVaR utility with the contract, EUR
    "u_L": "utility_l",
    "w_G": "gain_g",  # utility gain over no contract, EUR: the Nash bargaining terms
    "w_L": "gain_l",
    "log_w_G": "log_gain_g",
    "log_w_L": "log_gain_l",
    "VaR_G": "value_at_risk_g",  # EUR
    "VaR_L": "value_at_risk_l",
    "VaR_aux_G": "shortfall_below_var_g",  # per scenario, EUR, used for the CVaR
    "VaR_aux_L": "shortfall_below_var_l",
    "P_cha": "bess_charge",  # MW, from own PV
    "P_dis": "bess_discharge",  # MW, to the grid
    "SOC": "bess_soc",  # state of charge, MWh
    "binary_var": "bess_discharge_mode",  # 1: may discharge, 0: may charge
    "P_curt": "pv_curtailed",  # MW
    "q": "matched_power",  # MW of own energy counted towards the sufficiency target
}


class DataExporter:
    """Write the results of a model run to Hydra's output folder (outputs/<date>/<time>/):
    .hydra/           the settings the run used (written by Hydra)
    main.log          the run's log, Gurobi's output included (Hydra)
    solver_status.json   status, solve time, objective, best bound, gap, nodes
    scalar_results.json  every scalar variable: strike_price, baseload_volume, gain_g, ...  (only if solved)
    scenarios.csv     one row per scenario: probability, profits without the contract and,
                      if solved, every per-scenario variable, the gain and the matched share
    spot_prices.csv   inputs as matrices: index t, one column per scenario s0, s1, ...,
    pv_power.csv      as in data/scenarios/n<scenarios>_d<days>_seed<seed>/  [EUR/MWh, MW]
    load_power.csv
    <variable>.csv    every (t, scenario) variable, same layout (only if solved): bess_charge,
                      bess_discharge, bess_soc, bess_discharge_mode, pv_curtailed, matched_power
    bess_summary.csv  one row per scenario: battery revenue, energy, cycles  (only if solved)
    model.ilp         the conflicting constraints (IIS)                  (only if infeasible)
    multirun/<date>/<time>/sweep_<sweep_name>.csv   one row appended per run  (only in a sweep)

    Hydra makes a new folder for every run, so it always describes a single run.
    """

    def __init__(self, cfg, model) -> None:
        self.cfg = cfg
        self.model = model
        self.has_solution = model.m.SolCount > 0

    def run(self) -> None:
        self.set_paths()
        self.read_variables()
        self.export_solver_status()
        self.export_scalar_results()
        self.export_scenarios()
        self.export_timeseries()
        self.export_battery()
        self.export_iis()
        self.export_sweep_row()
        log.info("Exported results to %s", self.out_dir)

    def set_paths(self) -> None:
        self.out_dir = Path(self.cfg.paths.run)  # Hydra's output folder: new for every run, made by Hydra

    def read_variables(self) -> None:
        """Split the solution by index: scalars ("S"), per scenario ("profit_G[3]")
        and per time step and scenario ("SOC[12,3]"), named as in NAMES."""
        if not self.has_solution:
            return
        m = self.model.m
        all_vars = m.getVars()
        parts = pd.Series(m.getAttr("VarName", all_vars)).str.extract(
            r"^(?P<variable>\w+)(?:\[(?P<i>\d+)(?:,(?P<j>\d+))?\])?$"
        )
        parts["variable"] = parts["variable"].replace(NAMES).str.lower()  # names in the output files
        parts["value"] = m.getAttr("X", all_vars)
        is_scalar = parts["i"].isna()
        is_matrix = parts["j"].notna()
        is_scenario = ~is_scalar & ~is_matrix

        self.scalars = parts[is_scalar].set_index("variable")["value"]

        # One column per variable, one row per scenario (int index, so s10 sorts after s9)
        per_scenario = parts[is_scenario].assign(i=lambda df: df["i"].astype(int))
        self.per_scenario = per_scenario.pivot(index="i", columns="variable", values="value")
        self.per_scenario.index = self.scenario_names(self.per_scenario.index)

        # One (T, S) matrix per variable: self.matrices["bess_soc"][t, s]
        self.matrices = {}
        for name, group in parts[is_matrix].groupby("variable"):
            matrix = np.full((self.model.T, self.model.S), np.nan)
            matrix[group["i"].astype(int), group["j"].astype(int)] = group["value"]
            self.matrices[name] = matrix


    def export_solver_status(self) -> None:
        """solver_status.json: how the solve ended.
        best_bound and mip_gap show how far the solver got: check them before trusting the objective."""
        m = self.model.m

        def attr(name):
            """A Gurobi model attribute as a float, or None when Gurobi has no value for it."""
            try:
                return float(m.getAttr(name))
            except (gp.GurobiError, AttributeError):
                return None

        status = {
            "status": int(m.Status),
            "status_name": STATUS_NAMES.get(m.Status, "OTHER"),
            "solve_time_s": m.Runtime,
            "objective": attr("ObjVal") if self.has_solution else None,
            "best_bound": attr("ObjBound"),
            "mip_gap": attr("MIPGap") if self.has_solution else None,
            "node_count": attr("NodeCount"),
        }
        (self.out_dir / "solver_status.json").write_text(json.dumps(status, indent=2))

        if not self.has_solution:
            log.warning("No solution to export (Gurobi status %s)", status["status_name"])

    def export_scalar_results(self) -> None:
        if self.has_solution:
            (self.out_dir / "scalar_results.json").write_text(json.dumps(self.scalars.to_dict(), indent=2))

    def export_scenarios(self) -> None:
        """Per-scenario profits in EUR. Without the contract they are data, so always available;
        with the contract they are variables and need the solution."""
        model = self.model
        # Battery revenue without the contract (no-contract LP); 0 until the model has it
        rev_B_nc = np.asarray(getattr(model, "rev_B_nc", np.zeros(model.S)))
        df = pd.DataFrame(
            {
                "probability": model.p,
                "bess_revenue_no_contract": rev_B_nc,
                "profit_g_no_contract": np.asarray(model.rev_G) + rev_B_nc,
                "profit_l_no_contract": model.cost_L,
            },
            index=self.scenario_names(np.arange(model.S)),
        )
        if self.has_solution:
            df = df.join(self.per_scenario)
            # What the contract adds to each side's profit that week (battery included for G)
            df["gain_g"] = df["profit_g"] - df["profit_g_no_contract"]
            df["gain_l"] = df["profit_l"] - df["profit_l_no_contract"]

            # Matched share of the contracted energy M·H in each scenario (the target asks for >= theta)
            v = model.v
            M = float(v.M.X)
            g = model.P_G - v.P_curt.X - v.bess_p_cha.X + v.bess_p_dis.X  # g(t, ω)
            pv_only = model.P_G - v.P_curt.X  # PV after curtailment
            df["matched_share"] = model.dt * np.minimum(g, M).sum(axis=0) / (M * model.H)  # σ(ω)
            df["matched_share_pv"] = model.dt * np.minimum(pv_only, M).sum(axis=0) / (M * model.H)  # σᴾⱽ(ω)
        df.index.name = "scenario"
        df.to_csv(self.out_dir / "scenarios.csv")

    def export_timeseries(self) -> None:
        """Inputs, and every (T, S) variable if solved, one matrix per file."""
        self.write_matrix("spot_prices", self.model.spot)
        self.write_matrix("pv_power", self.model.P_G)
        self.write_matrix("load_power", self.model.P_L)
        if self.has_solution:
            for name, matrix in self.matrices.items():
                self.write_matrix(name, matrix)

    def export_battery(self) -> None:
        """bess_summary.csv, one row per scenario. Skipped without a solution or a battery."""
        if not self.has_solution or "bess_soc" not in self.matrices:
            return

        dt = self.model.dt
        spot = np.asarray(self.model.spot)
        cha, dis = self.matrices["bess_charge"], self.matrices["bess_discharge"]
        curt = self.matrices.get("pv_curtailed", np.zeros_like(cha))
        E_max = self.model.data.bess_size
        both = (cha > 1e-6) & (dis > 1e-6)  # charging and discharging in the same step

        summary = pd.DataFrame(index=self.scenario_names(np.arange(self.model.S)))
        summary["bess_revenue"] = dt * (spot * (dis - cha - curt)).sum(axis=0)  # EUR per week
        summary["energy_charged_mwh"] = dt * cha.sum(axis=0)
        summary["energy_discharged_mwh"] = dt * dis.sum(axis=0)
        summary["energy_curtailed_mwh"] = dt * curt.sum(axis=0)
        summary["full_cycles"] = summary["energy_discharged_mwh"] / E_max if E_max > 0 else 0.0
        summary["simultaneous_steps"] = both.sum(axis=0)  # charging and discharging at once, should be 0
        summary["simultaneous_steps_price_le_0"] = (both & (spot <= 0)).sum(axis=0)
        summary["simultaneous_mwh_price_gt_0"] = dt * (np.minimum(cha, dis) * (both & (spot > 0))).sum(axis=0)
        summary.index.name = "scenario"
        summary.to_csv(self.out_dir / "bess_summary.csv")

    def write_matrix(self, name: str, values) -> None:
        """One (T, S) matrix per file. A deterministic model's (T,) series counts as one scenario."""
        matrix = np.asarray(values).reshape(self.model.T, -1)
        df = pd.DataFrame(matrix, columns=self.scenario_names(np.arange(matrix.shape[1])))
        df.index.name = "t"
        df.to_csv(self.out_dir / f"{name}.csv")

    def export_iis(self) -> None:
        # The model computes the IIS when it finds the problem infeasible
        if self.model.m.Status == GRB.INFEASIBLE:
            self.model.m.write(str(self.out_dir / "model.ilp"))
            log.info("IIS written to %s", self.out_dir / "model.ilp")

    def earnings_percentiles(self) -> dict:
        """Distribution of each side's earnings over the scenarios, MEUR (for the fan charts).

        G_p5 ... G_p95        generator earnings with the contract (PV + CfD + battery)   (NaN without a solution)
        G_nc_p5 ... G_nc_p95  generator earnings without the contract: PV at spot + battery alone, as in D(G)
        L_...                 the same for the load (negative: its cost)
        The scenarios are equally likely, so plain percentiles are the probability-weighted ones.
        """
        quantiles = [5, 25, 50, 75, 95]
        sides = {
            "G": (self.model.rev_G + self.model.rev_B_nc, "profit_g"),  # (no-contract profit, solved column)
            "L": (self.model.cost_L, "profit_l"),
        }
        out = {}
        for side, (no_contract, column) in sides.items():
            without = np.percentile(no_contract, quantiles) / 1e6  # EUR -> MEUR
            if self.has_solution:
                with_contract = np.percentile(self.per_scenario[column].to_numpy(), quantiles) / 1e6
            else:
                with_contract = [np.nan] * len(quantiles)
            for q, w, nc in zip(quantiles, with_contract, without):
                out[f"{side}_p{q}"] = w
                out[f"{side}_nc_p{q}"] = nc
        return out

    def export_sweep_row(self) -> None:
        """Add this run as one row to results/sweep_<name>.csv (sweep runs only).

        Every run writes the same columns (NaN without a solution), so solved and unsolved
        runs line up under the header written by the first run.
        """
        if "sweep_name" not in self.cfg:
            return  # a normal run, not part of a sweep
        model, solved = self.model, self.has_solution

        def get(name):
            return float(self.scalars[name]) if solved else np.nan

        row = {
            "status": STATUS_NAMES.get(model.m.Status, "OTHER"),
            "beta_G": model.beta_G,
            "beta_L": model.beta_L,
            "alpha_G": model.alpha_G,
            "alpha_L": model.alpha_L,
            "tau": model.data.tau,
            "theta": model.theta,
            "E_max": model.E_max,
            "S": get("strike_price"),
            "M": get("baseload_volume"),
            "w_G": get("gain_g"),
            "w_L": get("gain_l"),
        }
        row["W"] = row["w_G"] + row["w_L"]
        row.update(self.earnings_percentiles())

        # Hydra's default launcher runs the jobs one after the other, so appending is safe
        path = Path(self.cfg.paths.sweep) / f"sweep_{self.cfg.sweep_name}.csv"  # multirun/<date>/<time>/
        pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)

    @staticmethod
    def scenario_names(indices) -> pd.Index:
        """s0, s1, ...: the column names of the input scenario files."""
        return "s" + pd.Index(indices).astype(str)
