import logging
from pathlib import Path
from types import SimpleNamespace

import gurobipy as gp
import numpy as np
from gurobipy import GRB, nlfunc
from omegaconf import DictConfig, OmegaConf

from .utils.risk import risk_adjusted

log = logging.getLogger(__name__)


class Model:
    def __init__(self, cfg: DictConfig, data) -> None:
        """Create the optimization model.

        Decision variables and constraints are added by later build steps.
        """
        self.cfg = cfg
        self.data = data

        # Intialize gurobipy model
        self.setup_gurobi_model()

    def build_model(self):
        self.add_parameters()
        self.add_variables()
        self.add_constraints()
        self.add_objective()

    def setup_gurobi_model(self):
        """Initialise the Gurobi model with the solver parameters of config/solver/ and the variable namespace."""
        # Gurobi parameters from config/solver/<name>.yaml, all at once through the environment.
        # write_mps is not a Gurobi parameter: solve() uses it.
        params = OmegaConf.to_container(self.cfg.solver, resolve=True)
        self.write_mps = params.pop("write_mps", False)
        params["LogToConsole"] = 0  # Gurobi's log, licence banner included, reaches console and main.log via logging
        self.env = gp.Env(params=params)  # shared with the no-contract model in battery_only_revenue()
        self.m = gp.Model("ppa_baseload_bess", env=self.env)

        # Settings the model needs whatever the config says
        self.m.Params.NonConvex = 2  # Allow the bilinear term S×M
        self.m.Params.OutputFlag = 1
        self.m.Params.DualReductions = 0  # Report INFEASIBLE or UNBOUNDED, not the ambiguous INF_OR_UNBD

        log.info("Initialized Gurobi model %r", self.m.ModelName)

    def add_battery(self, m, prefix: str = ""):
        """Battery feasible set B_ω: variables and constraints B1–B5, shape (T, S),
        added to the Gurobi model m. Used for the contract model, and in Step 5 for the no-contract LP."""
        dt = self.dt
        e = m.addMVar((self.T, self.S), lb=0, ub=self.E_max, name=f"{prefix}SOC")  # B2: 0 ≤ e ≤ E̅
        p_c = m.addMVar((self.T, self.S), lb=0, ub=self.P_bess, name=f"{prefix}P_cha")  # B3: 0 ≤ p^c ≤ P̅^B
        p_d = m.addMVar((self.T, self.S), lb=0, ub=self.P_bess, name=f"{prefix}P_dis")  # B3: 0 ≤ p^d ≤ P̅^B
        c = m.addMVar((self.T, self.S), lb=0, name=f"{prefix}P_curt")  # c ≥ 0: curtailed PV, MW

        z = m.addMVar(vtype=gp.GRB.BINARY, shape=(self.T, self.S), name=f"{prefix}binary_var")

        # B1: e_t = e_{t-1} + η^c·p^c_t·Δt − p^d_t·Δt/η^d,  e_0 = E_0
        m.addConstr(
            e[0, :] == self.E0 + dt * (self.eta_c * p_c[0, :] - p_d[0, :] / self.eta_d), name=f"{prefix}soc_start"
        )
        m.addConstr(
            e[1:, :] == e[:-1, :] + dt * (self.eta_c * p_c[1:, :] - p_d[1:, :] / self.eta_d), name=f"{prefix}soc"
        )

        # B4': p^c + c ≤ P^PV, PV is stored, curtailed or sold; charging only from own PV
        m.addConstr(p_c + c <= self.P_G, name=f"{prefix}charge_from_pv")
        # B5: e_T ≥ E_0, the LAST step only
        steps = round(24 / dt)                        # time steps per day (96)
        end_of_day = np.arange(steps - 1, self.T, steps)  # last step of each day: 95, 191, ..., 671
        m.addConstr(e[end_of_day, :] == self.E0, name=f"{prefix}soc_daily")

        # B6: no charging and discharging at once; big-M = P̅^B, the tightest valid value
        m.addConstr(p_c <= (1 - z) * self.P_bess)  # z = 0: may charge
        m.addConstr(p_d <= z * self.P_bess)  # z = 1: may discharge
        return e, p_c, p_d, c

    def battery_only_revenue(self) -> np.ndarray:
        """R⁰(ω), used in d_G: maximum battery revenue per scenario, pure spot arbitrage, shape (S,)."""
        m = gp.Model("bess_no_contract", env=self.env)  # same solver parameters as the contract model
        m.Params.OutputFlag = 0  # the battery set has binaries (B6), so this is a MILP
        e, p_c, p_d, c = self.add_battery(m)
        spot = np.asarray(self.spot)
        m.setObjective(self.dt * (spot * (p_d - p_c - c)).sum(), GRB.MAXIMIZE)
        m.optimize()
        assert m.Status == GRB.OPTIMAL, f"MILP battery, status {m.Status}"
        return self.dt * (spot * (p_d.X - p_c.X - c.X)).sum(axis=0)

    def add_parameters(self):
        log.info("Start adding parameters")

        sc = self.data.sc  # scenario data, every series has shape (T, S)
        self.p = sc.probabilities  # probability of each scenario, shape (S,)
        self.T = self.data.n_timesteps
        self.S = self.data.n_scenarios
        self.dt = self.data.dt  # hours per time step, MW * dt = MWh
        self.spot = sc.spot_prices  # EUR/MWh
        # Sum of the spot price over the horizon in each scenario, shape (S,): the spot value of 1 MW of baseload is dt * spot_sum[s]
        self.spot_sum = self.spot.sum(axis=0)

        # --- Risk aversion ---
        self.alpha_G, self.beta_G = self.data.alpha_G, self.data.beta_G  # generator
        self.alpha_L, self.beta_L = self.data.alpha_L, self.data.beta_L  # buyer

        # --- Generator ---
        solar = np.asarray(sc.solar).clip(min=0)
        self.P_G = self.data.solar_mw * solar / solar.max()  # P^PV = P̅^PV · ρ, MW, shape (T, S)
        # Revenue from selling all production at spot, without the contract
        self.rev_G = self.dt * (self.spot * self.P_G).sum(axis=0)  # EUR per scenario, shape (S,)

        # --- Buyer ---
        consumption = sc.consumption
        self.P_L = self.data.load_mw * consumption / consumption.mean()  # MW
        # Cost of buying all the load at spot, without the contract. A cost, so negative.
        self.cost_L = -self.dt * (self.spot * self.P_L).sum(axis=0)  # EUR per scenario, shape (S,)

        # --- Battery (inputs, Section 2) ---
        self.E_max = self.data.bess_size  # E̅: energy capacity, MWh
        self.P_bess = self.data.bess_size * self.data.bess_c_rate  # P̅^B = γ·E̅: charge/discharge power, MW
        self.eta_c = self.data.bess_eta_cha  # η^c: charging efficiency
        self.eta_d = self.data.bess_eta_dis  # η^d: discharging efficiency
        self.E0 = (
            self.data.bess_size * self.data.bess_SOC_start
        )  # E_0: energy at the start (and minimum at the end), MWh

        # Disagreement points: the utility without the contract, measured like u_G and u_L
        self.rev_B_nc = self.battery_only_revenue()  # EUR per scenario, shape (S,)
        self.d_G = risk_adjusted(self.rev_G + self.rev_B_nc, self.p, self.alpha_G, self.beta_G)  # EUR
        self.d_L = risk_adjusted(self.cost_L, self.p, self.alpha_L, self.beta_L)  # EUR

        # --- Sufficiency target (input, Section 2) ---
        self.theta = self.data.target  # θ: share of M·H that must be matched by own energy
        self.H = self.T * self.dt  # H = T·Δt: hours in the horizon

        log.info("End adding parameters")

    def add_variables(self):
        log.info("Start adding variables")
        self.v = SimpleNamespace()  # Namespace for all Gurobi decision variables

        # Contract
        self.v.S = self.m.addMVar(
            shape=(), lb=self.data.strike_lower, ub=self.data.strike_upper, name="S"
        )  # strike price, EUR/MWh
        self.v.M = self.m.addMVar(shape=(), lb=self.data.M_lower, ub=self.data.M_upper, name="M")  # baseload volume, MW

        # Generator
        self.v.profit_G = self.m.addMVar(self.S, lb=-GRB.INFINITY, name="profit_G")  # per scenario, EUR

        self.v.u_G = self.m.addVar(lb=-GRB.INFINITY, name="u_G")  # utility with the contract, EUR

        # Buyer
        self.v.profit_L = self.m.addMVar(self.S, lb=-GRB.INFINITY, name="profit_L")
        self.v.u_L = self.m.addVar(lb=-GRB.INFINITY, name="u_L")

        # Nash bargaining
        self.v.w_L = self.m.addVar(lb=1e-3, ub=1e6, name="w_L")
        self.v.w_G = self.m.addVar(lb=1e-3, ub=1e6, name="w_G")  # gain over no contract, EUR
        self.v.log_w_G = self.m.addVar(lb=-GRB.INFINITY, name="log_w_G")  # log of the generator's gain
        self.v.log_w_L = self.m.addVar(lb=-GRB.INFINITY, name="log_w_L")

        # CVaR terms
        self.v.VaR_G = self.m.addVar(lb=-GRB.INFINITY, name="VaR_G")  # EUR
        self.v.VaR_aux_G = self.m.addMVar(self.S, lb=0, name="VaR_aux_G")  # EUR, shape (S,)
        self.v.VaR_L = self.m.addVar(lb=-GRB.INFINITY, name="VaR_L")
        self.v.VaR_aux_L = self.m.addMVar(self.S, lb=0, name="VaR_aux_L")

        # BESS: feasible set B_ω (B1–B5), variables and constraints together
        self.v.bess_SOC, self.v.bess_p_cha, self.v.bess_p_dis, self.v.P_curt = self.add_battery(self.m)
        self.v.q = self.m.addMVar((self.T, self.S), lb=0, name="q")  # MW, shape (T, S)

        log.info("End adding variables")

    def add_constraints(self):
        log.info("Start adding contraints")
        v = self.v
        p = self.p
        dt = self.dt
        T = self.T

        # --- Generator ---
        self.rev_G_bess = dt * (self.spot * (v.bess_p_dis - v.bess_p_cha - v.P_curt)).sum(axis=0)
        self.m.addConstr(
            v.profit_G == dt * (T * v.S * v.M - self.spot_sum * v.M) + self.rev_G + self.rev_G_bess, name="profit_G"
        )

        self.cvar_G = v.VaR_G - (1 / (1 - self.alpha_G)) * (p @ v.VaR_aux_G)
        self.m.addConstr(v.u_G == (1 - self.beta_G) * (p @ v.profit_G) + self.beta_G * self.cvar_G, name="utility_G")

        self.m.addConstr(v.VaR_aux_G >= v.VaR_G - v.profit_G, name="cvar_aux_G")
        self.m.addConstr(v.w_G == v.u_G - self.d_G, name="gain_G")

        # --- Sufficiency target ---
        g = self.P_G - v.P_curt - v.bess_p_cha + v.bess_p_dis  # g(t, ω) = PV − c − pᶜ + pᵈ, net output, MW
        self.m.addConstr(v.q <= g, name="match_le_g")  # T1: q ≤ g
        self.m.addConstr(v.q <= v.M, name="match_le_M")  # T2: q ≤ M
        self.m.addConstr(
            dt * v.q.sum(axis=0) >= self.theta * self.H * v.M, name="sufficiency"
        )  # T3: Δt·Σ q ≥ θ·M·H, per ω

        # --- Buyer ---
        self.m.addConstr(v.profit_L == dt * (-T * v.S * v.M + self.spot_sum * v.M) + self.cost_L, name="profit_L")

        self.cvar_L = v.VaR_L - (1 / (1 - self.alpha_L)) * (p @ v.VaR_aux_L)
        self.m.addConstr(v.u_L == (1 - self.beta_L) * (p @ v.profit_L) + self.beta_L * self.cvar_L, name="utility_L")

        self.m.addConstr(v.VaR_aux_L >= v.VaR_L - v.profit_L, name="cvar_aux_L")
        self.m.addConstr(v.w_L == v.u_L - self.d_L, name="gain_L")

        # --- Nash bargaining ---
        # Gurobi 14: nonlinear constraints (NLConstr) replace the deprecated addGenConstrLog
        self.m.addConstr(v.log_w_G == nlfunc.log(v.w_G), name="log_gain_G")  # log_w_G = log(w_G)
        self.m.addConstr(v.log_w_L == nlfunc.log(v.w_L), name="log_gain_L")

        log.info("End adding contraints")

    def add_objective(self):
        log.info("Start adding objective")

        self.obj_expression = self.data.tau * self.v.log_w_G + (1 - self.data.tau) * self.v.log_w_L

        self.m.setObjective(self.obj_expression, GRB.MAXIMIZE)
        log.info("End adding objective")

    def solve(self):
        if self.write_mps:  # config/solver: write_mps: true
            self.m.write(str(Path(self.cfg.paths.run) / "model.mps.bz2"))

        log.info("Solving the model...")
        self.m.optimize()

        if self.m.Status == GRB.INFEASIBLE:
            log.warning("Model is infeasible, computing the IIS")
            self._compute_iis()
            return

        if self.m.Status != GRB.OPTIMAL:
            log.warning("Model did not reach optimality, Gurobi status %d", self.m.Status)
            return

        log.info("Optimal, objective %.6g", self.m.ObjVal)
        w_G, w_L = self.v.w_G.X, self.v.w_L.X
        log.info("Gains: w_G = %.6g, w_L = %.6g, total = %.6g EUR", w_G, w_L, w_G + w_L)
        log.info("Generator share of the gain = %.3f (tau = %.3f)", w_G / (w_G + w_L), self.data.tau)

    def _compute_iis(self):
        """Log a minimal set of constraints and bounds that cannot all hold (the IIS).

        The exporter writes it to results/<label>/model.ilp.
        """
        m = self.m
        m.computeIIS()

        def in_iis(objects, name_attr, iis_attr):
            """Names of the objects that are part of the IIS."""
            names = np.array(m.getAttr(name_attr, objects), dtype=object)
            return names[np.array(m.getAttr(iis_attr, objects), dtype=bool)]

        # Linear, quadratic (here: those with S * M), general and nonlinear (log) constraints are separate lists in Gurobi
        constrs = np.concatenate(
            [
                in_iis(m.getConstrs(), "ConstrName", "IISConstr"),
                in_iis(m.getQConstrs(), "QCName", "IISQConstr"),
                in_iis(m.getGenConstrs(), "GenConstrName", "IISGenConstr"),
                in_iis(m.getNLConstrs(), "NLCName", "IISNLConstr"),
            ]
        )
        bounds = np.concatenate(
            [in_iis(m.getVars(), "VarName", "IISLB") + " lb", in_iis(m.getVars(), "VarName", "IISUB") + " ub"]
        )
        log.warning("IIS constraints: %s", ", ".join(constrs))
        log.warning("IIS bounds: %s", ", ".join(bounds))
