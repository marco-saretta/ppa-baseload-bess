import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from gurobipy import GRB
from omegaconf import OmegaConf

from ..utils.logger import get_logger

log = get_logger(__name__)

# Gurobi status code -> name, for the statuses this model can end with
STATUS_NAMES = {
    GRB.OPTIMAL: "OPTIMAL",
    GRB.INFEASIBLE: "INFEASIBLE",
    GRB.INF_OR_UNBD: "INF_OR_UNBD",
    GRB.UNBOUNDED: "UNBOUNDED",
    GRB.TIME_LIMIT: "TIME_LIMIT",
    GRB.SUBOPTIMAL: "SUBOPTIMAL",
}

# (T, S) battery variables, written as matrices in the same layout as spot_prices.csv
BATTERY_VARS = ["P_cha", "P_dis", "SOC", "P_curt"]


class DataExporter:
    """Write the results of a model run to results/<label>/:
    config.yaml       the settings the run used
    results.csv       solver status, solve time and objective
    variables.csv     value of every scalar decision variable            (only if solved)
    scenarios.csv     one row per scenario: probability, profit of each side without the
                      contract, every variable indexed by scenario and
                      the gain over no contract                          (variables only if solved)
    spot_prices.csv   model inputs as matrices, index t and one column per scenario s0, s1, ...,
    P_G.csv           the same layout as the input files in data/scenarios/<label>/
    P_L.csv
    P_cha.csv         battery charge and discharge [MW], state of charge [MWh],
    P_dis.csv         same layout                                        (only if solved)
    SOC.csv
    battery.csv       one row per scenario: battery revenue, energy, cycles (only if solved)
    model.ilp         the conflicting constraints (IIS)                  (only if infeasible)
    results/<sweep_name>.csv   one row appended per run                  (only in a sweep)

    The folder is emptied first, so it always describes a single run.
    """

    def __init__(self, cfg, model) -> None:
        self.cfg = cfg
        self.model = model
        self.has_solution = model.m.SolCount > 0

    def run(self) -> None:
        self.set_paths()
        self.read_variables()
        self.export_config()
        self.export_results()
        self.export_variables()
        self.export_scenarios()
        self.export_timeseries()
        self.export_battery()
        self.export_iis()
        self.export_sweep_row()
        log.info(f"Exported results to {self.out_dir}")

    def set_paths(self) -> None:
        self.out_dir = Path(self.cfg.paths.results) / self.cfg.simulations.label
        shutil.rmtree(self.out_dir, ignore_errors=True)  # remove the files of an earlier run
        self.out_dir.mkdir(parents=True)

    def read_variables(self) -> None:
        """Split the solution by index: scalars ("S"), per scenario ("profit_G[3]")
        and per time step and scenario ("SOC[12,3]")."""
        if not self.has_solution:
            return
        m = self.model.m
        all_vars = m.getVars()
        parts = pd.Series(m.getAttr("VarName", all_vars)).str.extract(
            r"^(?P<variable>\w+)(?:\[(?P<i>\d+)(?:,(?P<j>\d+))?\])?$"
        )
        parts["value"] = m.getAttr("X", all_vars)
        is_scalar = parts["i"].isna()
        is_matrix = parts["j"].notna()
        is_scenario = ~is_scalar & ~is_matrix

        self.scalars = parts[is_scalar].set_index("variable")["value"]

        # One column per variable, one row per scenario (int index, so s10 sorts after s9)
        per_scenario = parts[is_scenario].assign(i=lambda df: df["i"].astype(int))
        self.per_scenario = per_scenario.pivot(index="i", columns="variable", values="value")
        self.per_scenario.index = self.scenario_names(self.per_scenario.index)

        # One (T, S) matrix per variable: self.matrices["SOC"][t, s]
        self.matrices = {}
        for name, group in parts[is_matrix].groupby("variable"):
            matrix = np.full((self.model.T, self.model.S), np.nan)
            matrix[group["i"].astype(int), group["j"].astype(int)] = group["value"]
            self.matrices[name] = matrix

    def export_config(self) -> None:
        (self.out_dir / "config.yaml").write_text(OmegaConf.to_yaml(self.cfg, resolve=True))

    def export_results(self) -> None:
        m = self.model.m
        results = pd.Series(
            {
                "status": m.Status,
                "status_name": STATUS_NAMES.get(m.Status, "OTHER"),
                "solve_time_s": m.Runtime,
                "objective": m.ObjVal if self.has_solution else np.nan,
            },
            name="value",
        )
        results.index.name = "key"
        results.to_csv(self.out_dir / "results.csv")

        if not self.has_solution:
            log.warning(f"No solution to export (Gurobi status {results['status_name']})")

    def export_variables(self) -> None:
        if self.has_solution:
            self.scalars.to_csv(self.out_dir / "variables.csv")

    def export_scenarios(self) -> None:
        """Per-scenario profits in EUR. Without the contract they are data, so always available;
        with the contract they are variables and need the solution."""
        model = self.model
        # Battery revenue without the contract (no-contract LP); 0 until the model has it
        rev_B_nc = np.asarray(getattr(model, "rev_B_nc", np.zeros(model.S)))
        df = pd.DataFrame(
            {
                "probability": model.p,
                "battery_revenue_no_contract": rev_B_nc,
                "profit_G_no_contract": np.asarray(model.rev_G) + rev_B_nc,
                "profit_L_no_contract": model.cost_L,
            },
            index=self.scenario_names(np.arange(model.S)),
        )
        if self.has_solution:
            df = df.join(self.per_scenario)
            df["gain_G"] = df["profit_G"] - np.asarray(model.rev_G)  # what the contract pays or costs G that week
            df["gain_L"] = df["profit_L"] - df["profit_L_no_contract"]  # L = −gain_G
            if "profit_G_bess" in df:
                df["gain_G_bess"] = (
                    df["profit_G_bess"] - df["profit_G_no_contract"]
                )  # what the contract pays or costs G + BESS that week
        df.index.name = "scenario"
        df.to_csv(self.out_dir / "scenarios.csv")

        v = model.v
        M = float(v.M.X)
        g = model.P_G - v.P_curt.X - v.bess_p_cha.X + v.bess_p_dis.X  # g(t, ω)
        pv_only = model.P_G - v.P_curt.X  # PV after curtailment
        df["matched_share"] = model.dt * np.minimum(g, M).sum(axis=0) / (M * model.H)  # σ(ω)
        df["matched_share_pv"] = model.dt * np.minimum(pv_only, M).sum(axis=0) / (M * model.H)  # σᴾⱽ(ω)

    def export_timeseries(self) -> None:
        self.write_matrix("spot_prices", self.model.spot)
        self.write_matrix("P_G", self.model.P_G)
        self.write_matrix("P_L", self.model.P_L)

    def export_battery(self) -> None:
        """Battery operation as (T, S) matrices and battery.csv with one row per scenario.
        Skipped without a solution or a battery."""
        if not self.has_solution or "SOC" not in self.matrices:
            return
        for name in BATTERY_VARS:
            if name in self.matrices:
                self.write_matrix(name, self.matrices[name])

        dt = self.model.dt
        spot = np.asarray(self.model.spot)
        cha, dis = self.matrices["P_cha"], self.matrices["P_dis"]
        curt = self.matrices.get("P_curt", np.zeros_like(cha))  # 0 before Step 3
        E_max = self.model.data.bess_size
        both = (cha > 1e-6) & (dis > 1e-6)  # charging and discharging in the same step

        summary = pd.DataFrame(index=self.scenario_names(np.arange(self.model.S)))
        summary["battery_revenue"] = dt * (spot * (dis - cha - curt)).sum(axis=0)  # EUR per week
        summary["energy_charged_MWh"] = dt * cha.sum(axis=0)
        summary["energy_discharged_MWh"] = dt * dis.sum(axis=0)
        summary["energy_curtailed_MWh"] = dt * curt.sum(axis=0)
        summary["full_cycles"] = summary["energy_discharged_MWh"] / E_max if E_max > 0 else 0.0
        summary["simultaneous_steps"] = both.sum(axis=0)  # should be ~0 after Step 3
        summary["simultaneous_steps_price_le_0"] = (both & (spot <= 0)).sum(axis=0)
        summary["simultaneous_MWh_price_gt_0"] = dt * (np.minimum(cha, dis) * (both & (spot > 0))).sum(axis=0)
        summary.index.name = "scenario"
        summary.to_csv(self.out_dir / "battery.csv")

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
            log.info(f"IIS written to {self.out_dir / 'model.ilp'}")

    def earnings_percentiles(self) -> dict:
        """Distribution of each side's earnings over the scenarios, MEUR (for the fan charts).

        G_p5 ... G_p95        generator earnings with the contract (PV + CfD + battery)   (NaN without a solution)
        G_nc_p5 ... G_nc_p95  generator earnings without the contract: PV at spot + battery alone, as in D(G)
        L_...                 the same for the load (negative: its cost)
        The scenarios are equally likely, so plain percentiles are the probability-weighted ones.
        """
        quantiles = [5, 25, 50, 75, 95]
        sides = {
            "G": (self.model.rev_G + self.model.rev_B_nc, "profit_G"),  # (no-contract profit, solved column)
            "L": (self.model.cost_L, "profit_L"),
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
            "S": get("S"),
            "M": get("M"),
            "w_G": get("w_G"),
            "w_L": get("w_L"),
        }
        row["W"] = row["w_G"] + row["w_L"]
        row.update(self.earnings_percentiles())

        # Hydra's default launcher runs the jobs one after the other, so appending is safe
        path = Path(self.cfg.paths.results) / f"sweep_{self.cfg.sweep_name}.csv"
        pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)

    @staticmethod
    def scenario_names(indices) -> pd.Index:
        """s0, s1, ...: the column names of the input scenario files."""
        return "s" + pd.Index(indices).astype(str)
