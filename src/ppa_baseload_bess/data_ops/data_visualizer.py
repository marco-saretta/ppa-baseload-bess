from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNG files, open no windows
import matplotlib.pyplot as plt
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
        self.run()  # the runner only creates the object

    def run(self) -> None:
        if not (self.out_dir / "battery.csv").exists():
            log.info("No battery results, skipping battery plots")
            return
        self.read_results()
        self.plot_soc(first_day=2, n_days=1)  # one day: day 3 (days count from 0)
        log.info(f"Saved battery figures to {self.out_dir}")

    def read_results(self) -> None:
        def read(name):
            return pd.read_csv(self.out_dir / f"{name}.csv", index_col="t")

        self.spot = read("spot_prices")
        self.P_G = read("P_G")
        self.soc = read("SOC")
        self.M = pd.read_csv(self.out_dir / "variables.csv", index_col="variable")["value"]["M"]

    # PV output, contract M and battery state of charge, with the DA price.
    # One row per scenario, the whole week, the SAME scales in every row.
    def plot_soc(self, first_day: int = 0, n_days: int = 7) -> None:
        steps_per_day = round(24 / self.dt)
        rows = slice(first_day * steps_per_day, (first_day + n_days) * steps_per_day)
        spot, P_G, soc = self.spot.iloc[rows], self.P_G.iloc[rows], self.soc.iloc[rows]

        hours = spot.index.to_numpy() * self.dt  # hours since the start of the week
        start, end = 24 * first_day, 24 * (first_day + n_days)
        tick_step = 3 if n_days == 1 else 24  # every 3 h for one day, every midnight for longer

        scenarios = list(spot.columns)
        fig, axes = plt.subplots(
            len(scenarios), 1, figsize=(14, 2.2 * len(scenarios)), sharex=True, sharey=True, squeeze=False
        )
        axes = axes[:, 0]
        price_axes = []

        for ax, s in zip(axes, scenarios):
            ax.plot(hours, P_G[s], color="C2", linewidth=1, label="PV output [MW]")
            ax.axhline(self.M, color="C0", linestyle="--", linewidth=1.2, label=f"Contract volume M = {self.M:.2f} MW")
            ax.fill_between(hours, soc[s], color="C1", alpha=0.35, linewidth=0, label="State of charge [MWh]")
            ax.plot(hours, soc[s], color="C1", linewidth=1)
            ax.set_ylabel(s, rotation=0, labelpad=15)
            for midnight in range(start, end + 1, 24):
                ax.axvline(midnight, color="gray", linewidth=0.4, alpha=0.4)

            ax2 = ax.twinx()
            ax2.plot(hours, spot[s], color="gray", linewidth=0.8, alpha=0.7, label="DA price [EUR/MWh]")
            ax2.grid(False)
            price_axes.append(ax2)

        # Same price scale in every row: the range over the plotted window, with 5% margin
        lo, hi = spot.min().min(), spot.max().max()
        margin = 0.05 * (hi - lo)
        for ax2 in price_axes:
            ax2.set_ylim(lo - margin, hi + margin)
        axes[0].set_ylim(bottom=0)  # sharey=True, so this holds for every row

        axes[-1].set_xlabel("Time [hours since start of week]")
        axes[-1].set_xticks(range(start, end + 1, tick_step))
        axes[-1].set_xlim(start, end)
        fig.supylabel("PV, M [MW]   |   SoC [MWh]")
        fig.text(0.99, 0.5, "DA price [EUR/MWh]", rotation=90, va="center", ha="right")

        handles, labels = axes[0].get_legend_handles_labels()
        h, l = price_axes[0].get_legend_handles_labels()
        fig.legend(handles + h, labels + l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0.01, 0, 0.97, 0.97))
        name = "soc_week" if n_days == 7 else f"soc_day{first_day + 1}" if n_days == 1 else f"soc_days{first_day + 1}-{first_day + n_days}"
        self.save(fig, name)

    def save(self, fig, name: str) -> None:
        fig.savefig(self.out_dir / f"{name}.png", dpi=150)
        plt.close(fig)


def plot_sweep(sweep_name: str, x: str, x_label: str, kind: str = "line") -> None:
    """S, M, w_G, w_L of every run in results/<sweep_name>.csv against the column x.
    kind="bar" for a few cases (with vs without BESS), "line" for a sweep (target)."""
    df = pd.read_csv(RESULTS / f"{sweep_name}.csv").sort_values(x)
    ok = df[df["status"] == "OPTIMAL"]
    failed = df[df["status"] != "OPTIMAL"]
    log.info("Sweep %s:\n%s", sweep_name, df.drop(columns="label").to_string(index=False))

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for ax, (col, label, scale) in zip(axes.flat, QUANTITIES):
        if kind == "bar":
            ax.bar(ok[x].astype(str), ok[col] / scale, color="C0")
        else:
            ax.plot(ok[x], ok[col] / scale, marker="o", color="C0")
            for x_failed in failed[x]:  # infeasible runs: a result in itself
                ax.axvline(x_failed, color="gray", linestyle="--", alpha=0.6)
        ax.set_ylabel(label)
    for ax in axes[1]:
        ax.set_xlabel(x_label)
    title = f"Contract vs {x_label}"
    if len(failed):
        title += f"  (infeasible at {x} = {', '.join(map(str, failed[x]))})"
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(RESULTS / f"{sweep_name}.png", dpi=150)
    plt.close(fig)


class SweepCallback(Callback):
    """Empty results/<sweep_name>.csv before the sweep, plot it after the last run."""

    def __init__(self, sweep_name: str, x: str, x_label: str, kind: str = "line") -> None:
        self.sweep_name, self.x, self.x_label, self.kind = sweep_name, x, x_label, kind

    def on_multirun_start(self, config, **kwargs) -> None:
        (RESULTS / f"{self.sweep_name}.csv").unlink(missing_ok=True)  # no rows from an earlier sweep

    def on_multirun_end(self, config, **kwargs) -> None:
        plot_sweep(self.sweep_name, self.x, self.x_label, self.kind)