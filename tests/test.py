from pathlib import Path

from hydra import compose, initialize

from ppa_baseload_bess import Runner

ROOT = Path(__file__).resolve().parents[1]  # the repo root


def test_runner_smoke(tmp_path):
    """Runner(cfg).run() should complete without raising, end to end."""
    # paths.root and paths.run come from Hydra's runtime, which only @hydra.main sets: give them under compose()
    with initialize(version_base=None, config_path="../config"):
        cfg = compose(
            config_name="config",
            overrides=["simulations=default", f"paths.root={ROOT}", f"paths.run={tmp_path}"],
        )

    Runner(cfg).run()
