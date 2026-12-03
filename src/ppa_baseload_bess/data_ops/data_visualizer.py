from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNG files, open no windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from hydra.experimental.callback import Callback

from ..utils.logger import get_logger

log = get_logger(__name__)

plt.rcParams.update({"figure.figsize": (8, 4), "axes.grid": True, "grid.alpha": 0.3})

RESULTS = Path("results")  # must be the same folder as cfg.paths.results
QUANTITIES = [  # column, axis label, scale
    ("S", "Strike S [EUR/MWh]", 1),
    ("M", "Volume M [MW]", 1),
    ("w_G", "Generator gain w_G [kEUR]", 1e3),
    ("w_L", "Buyer gain w_L [kEUR]", 1e3),
]


class DataVisualizer:
    """Draw the figures of one run from the CSV files in results/<label>/.
    Reads and plots only; every number comes from data_exporter."""

    def __init__(self, cfg, model) -> None:
        self.cfg = cfg
        self.model = model
        self.out_dir = Path(cfg.paths.results) / cfg.simulations.label
        self.dt = model.dt
        self.steps = round(24 / self.dt)
        self.run()  # the runner only creates the object

    def run(self) -> None:
        if not (self.out_dir / "battery.csv").exists():
            log.info("No battery results, skipping battery plots")
            return
        self.read_results()
        cases = self.select_cases()
        limits = self.common_limits(cases)
        for case, (s, day) in cases.items():
            self.plot_case(case, s, day, limits)
        log.info(f"Saved battery figures to {self.out_dir}")

    def read_results(self) -> None:
        def read(name):
            return pd.read_csv(self.out_dir / f"{name}.csv", index_col="t")

        self.spot = read("spot_prices")
        self.P_G = read("P_G")
        self.p_cha = read("P_cha")
        self.p_dis = read("P_dis")
        self.soc = read("SOC")
        variables = pd.read_csv(self.out_dir / "variables.csv", index_col="variable")["value"]
        self.S, self.M = variables["S"], variables["M"]
        self.profit_G = pd.read_csv(self.out_dir / "scenarios.csv", index_col="scenario")["profit_G"]

    def select_cases(self) -> dict:
        """Three scenarios, ranked by the generator's profit with the contract:
        the worst week (the one that sets CVaR), the median week and the best week.
        In each, the day with the largest price spread, where the battery is used most."""
        ranked = self.profit_G.sort_values().index  # lowest profit first
        scenarios = {"worst": ranked[0], "median": ranked[len(ranked) // 2], "best": ranked[-1]}
        cases = {}
        for case, s in scenarios.items():
            daily = self.spot[s].to_numpy().reshape(-1, self.steps)  # one row per day
            day = int(np.argmax(daily.max(axis=1) - daily.min(axis=1)))
            cases[case] = (s, day)
        return cases

    def rows(self, day: int) -> slice:
        return slice(day * self.steps, (day + 1) * self.steps)

    def common_limits(self, cases: dict) -> dict:
        """The same y-scale in the three figures: the range over the three plotted days."""
        windows = [(s, self.rows(day)) for s, day in cases.values()]

        def span(df, extra=()):
            values = np.concatenate([df[s].iloc[r].to_numpy() for s, r in windows] + [np.atleast_1d(extra)])
            return values.min(), values.max()

        price_lo, price_hi = span(self.spot, self.S)
        pad = 0.05 * (price_hi - price_lo) if price_hi > price_lo else 1.0
        pv_hi = span(self.P_G, self.M)[1]
        p_lim = 1.05 * self.model.P_bess if self.model.P_bess > 0 else 1.0
        return {"price": (price_lo - pad, price_hi + pad), "pv": (0, 1.05 * pv_hi), "bess": (-p_lim, p_lim)}

    def plot_case(self, case: str, s: str, day: int, limits: dict) -> None:
        """Three panels for one day of scenario s:
        (a) DA price and strike S, (b) PV output and contract volume M,
        (c) battery: charging from PV (+) and discharging to the grid (−)."""
        r = self.rows(day)
        hours = np.arange(self.steps) * self.dt  # hour of the day, start of each step

        fig, (ax_a, ax_b, ax_c) = plt.subplots(3, 1, figsize=(9, 8), sharex=True)

        # (a) Day-ahead price and PPA strike price
        ax_a.plot(hours, self.spot[s].iloc[r], color="C0", linewidth=1.2, label="Spot price")
        ax_a.axhline(self.S, color="C1", linestyle="--", linewidth=1.2, label=f"PPA strike S = {self.S:.1f} EUR/MWh")
        ax_a.set_ylabel("Price [EUR/MWh]")
        ax_a.set_ylim(*limits["price"])
        ax_a.legend(loc="upper left")
        ax_a.set_title("(a)", loc="left")

        # (b) PV output and contracted baseload
        ax_b.plot(hours, self.P_G[s].iloc[r], color="C0", linewidth=1.2, label="PV generation")
        ax_b.axhline(self.M, color="C1", linewidth=1.2, label=f"Contracted volume M = {self.M:.2f} MW")
        ax_b.set_ylabel("Power [MW]")
        ax_b.set_ylim(*limits["pv"])
        ax_b.legend(loc="upper left")
        ax_b.set_title("(b)", loc="left")

        # (c) Battery: charging from PV (+), discharging to the grid (−)
        ax_c.plot(hours, self.p_cha[s].iloc[r], color="C2", linewidth=1.2, label="PV to battery")
        ax_c.plot(hours, -self.p_dis[s].iloc[r], color="C3", linewidth=1.2, label="Battery to grid")
        ax_c.axhline(0, color="black", linewidth=0.6)
        ax_c.set_ylabel("Power [MW]")
        ax_c.set_ylim(*limits["bess"])
        P_bess = self.model.P_bess
        if P_bess > 0:
            ax_c.set_yticks(np.linspace(-P_bess, P_bess, 5))  # e.g. -5, -2.5, 0, 2.5, 5 MW

        ax_soc = ax_c.twinx()  # state of charge on a second y-axis [MWh]
        ax_soc.plot(hours + self.dt, self.soc[s].iloc[r], color="C4", linewidth=1.5, label="State of charge")
        ax_soc.set_ylabel("State of charge [MWh]")
        E_max = self.model.E_max
        soc_lim = 1.05 * E_max if E_max > 0 else 1
        ax_soc.set_ylim(-soc_lim, soc_lim)  # same layout as the power axis: 0 MWh on the 0 MW line
        if E_max > 0:
            soc_ticks = np.linspace(-E_max, E_max, 5)
            ax_soc.set_yticks(soc_ticks)
            ax_soc.set_yticklabels([f"{v:g}" if v >= 0 else "" for v in soc_ticks])  # no negative energy labels
        ax_soc.grid(False)

        handles, labels = ax_c.get_legend_handles_labels()
        h, l = ax_soc.get_legend_handles_labels()
        ax_c.legend(handles + h, labels + l, loc="upper left")
        ax_c.set_title("(c)", loc="left")

        ax_c.set_xlabel("Time [hours]")
        ax_c.set_xticks(range(0, 25, 2))
        ax_c.set_xlim(0, 24)
        fig.suptitle(f"{case.capitalize()} week for the generator: scenario {s}, day {day + 1}")
        fig.tight_layout()
        self.save(fig, f"fig14_{case}_{s}_day{day + 1}")

    def save(self, fig, name: str) -> None:
        fig.savefig(self.out_dir / f"{name}.png", dpi=150)
        plt.close(fig)
