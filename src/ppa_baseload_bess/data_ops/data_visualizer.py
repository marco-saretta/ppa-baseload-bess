from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNG files, open no windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from hydra.experimental.callback import Callback

from ..utils.logger import get_logger

log = get_logger(__name__)

BLUE = "#2a78d6"    # generator
ORANGE = "#eb6834"  # load
GRAY = "#52514e"    # reference lines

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

def plot_beta_heatmaps(S_grid, M_grid, out_path) -> None:
    """Strike price (top) and volume (bottom) for every pair of risk aversions.

    S_grid, M_grid: tables with beta_G as rows and beta_L as columns; NaN = no solution.
    """
    # Blue (low) -> light -> red (high); squares without a solution in grey
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#d3d1c7")

    fig, axes = plt.subplots(2, 1, figsize=(6, 10))
    panels = [(S_grid, "Strike price S* (EUR/MWh)"), (M_grid, "Contract volume M* (MW)")]

    for ax, (grid, label) in zip(axes, panels):
        # One colored square per (beta_L, beta_G); masked_invalid makes NaN "bad" -> grey
        image = ax.imshow(np.ma.masked_invalid(grid.to_numpy()), cmap=cmap, origin="lower")
        fig.colorbar(image, ax=ax, label=label)

        # The beta values as tick labels; origin="lower" puts beta_G = 0 at the bottom
        ax.set_xticks(range(len(grid.columns)), grid.columns)
        ax.set_yticks(range(len(grid.index)), grid.index)
        ax.set_xlabel("Load risk aversion β_L")
        ax.set_ylabel("Generator risk aversion β_G")
        ax.set_title(label, loc="left", fontsize=11)
        ax.grid(False)  # no grid lines across the squares

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


class SweepHeatmapCallback(Callback):
    """Hydra calls this before the first and after the last run of a --multirun sweep.

    Registered in config/sweep/beta_grid.yaml under hydra.callbacks.
    The callback runs in the folder the command was started from (the repo root), so results/ is relative.
    """

    def __init__(self, sweep_name: str) -> None:
        self.table_path = Path("results") / f"sweep_{sweep_name}.csv"  # filled by DataExporter.export_sweep_row()
        self.plot_path = Path("results") / f"{sweep_name}_heatmaps.png"

    def on_multirun_start(self, config, **kwargs) -> None:
        # Start from an empty table, otherwise rows from an earlier sweep would be mixed in
        self.table_path.unlink(missing_ok=True)

    def on_multirun_end(self, config, **kwargs) -> None:
        table = pd.read_csv(self.table_path)

        # From one row per run to two grids: beta_G as rows, beta_L as columns
        S_grid = table.pivot(index="beta_G", columns="beta_L", values="S")
        M_grid = table.pivot(index="beta_G", columns="beta_L", values="M")

        plot_beta_heatmaps(S_grid, M_grid, self.plot_path)
        log.info(f"Saved {self.plot_path}")


def plot_earnings_fan(table, x, x_label, out_path) -> None:
    """Each side's earnings over the scenarios, against one swept parameter.

    Line: median. Dark band: P25-P75. Light band: P5-P95. Dotted: P5, P50, P95 without a contract.
    table: one row per run (from DataExporter.export_sweep_row), sorted by x.
    """
    fig, axes = plt.subplots(2, 1, figsize=(5, 7), sharex=True)
    panels = [(axes[0], "G", BLUE, "Generator earnings (MEUR)"), (axes[1], "L", ORANGE, "Load earnings (MEUR)")]

    for ax, side, color, ylabel in panels:
        ax.fill_between(table[x], table[f"{side}_p5"], table[f"{side}_p95"], color=color, alpha=0.2,
                        linewidth=0, label="P5–P95", zorder=2)
        ax.fill_between(table[x], table[f"{side}_p25"], table[f"{side}_p75"], color=color, alpha=0.45,
                        linewidth=0, label="P25–P75", zorder=3)
        ax.plot(table[x], table[f"{side}_p50"], color=color, linewidth=2, label="median", zorder=4)

        # Without a contract: the same in every run, so the first row is enough
        for q in [5, 50, 95]:
            ax.axhline(table[f"{side}_nc_p{q}"].iloc[0], color=GRAY, linestyle=":", linewidth=1, zorder=1,
                       label="no contract (P5, P50, P95)" if q == 5 else None)
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, loc="best", fontsize=8)

    axes[0].set_title("Baseload", fontsize=11)
    axes[1].set_xlabel(x_label)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


class SweepFanCallback(Callback):
    """Hydra calls this before the first and after the last run of a sweep.

    Draws results/<sweep_name>_earnings_vs_<x>.png from results/sweep_<sweep_name>.csv.
    fixed: keep only the runs with these values, e.g. {"beta_G": 0.5} selects one row of the beta grid.
    The callback runs in the folder the command was started from (the repo root), so results/ is relative.
    """

    def __init__(self, sweep_name: str, x: str, x_label: str, fixed=None) -> None:
        self.x = x  # column of the sweep table on the horizontal axis, e.g. "beta_L"
        self.x_label = x_label
        self.fixed = dict(fixed or {})  # e.g. {"beta_G": 0.5}
        self.table_path = Path("results") / f"sweep_{sweep_name}.csv"  # filled by DataExporter.export_sweep_row()
        self.plot_path = Path("results") / f"{sweep_name}_earnings_vs_{x}.png"

    def on_multirun_start(self, config, **kwargs) -> None:
        self.table_path.unlink(missing_ok=True)  # start from an empty table

    def on_multirun_end(self, config, **kwargs) -> None:
        table = pd.read_csv(self.table_path)
        for column, value in self.fixed.items():  # keep one slice of the grid
            table = table[np.isclose(table[column], value)]
        plot_earnings_fan(table.sort_values(self.x), self.x, self.x_label, self.plot_path)
        log.info(f"Saved {self.plot_path}")