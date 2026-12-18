"""Log lines tagged with the pipeline stage, on Hydra's console and <output dir>/main.log.
Modules only do  log = logging.getLogger(__name__).

    15:47:57 INFO    [solve]      model: Optimal, objective 8.90817
"""

import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar

_STAGE: ContextVar[str] = ContextVar("stage", default="run")


class _StageFilter(logging.Filter):
    """Adds record.stage, e.g. "[solve]", the enclosing stage() block, and
    record.source, the logger name without the package prefix, e.g. "model" or "gurobipy"."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.stage = f"[{_STAGE.get()}]"
        record.source = record.name.removeprefix("ppa_baseload_bess.")
        return True


def setup_logging() -> None:
    """Restyle Hydra's handlers (console and main.log). Call once, at the start of the run."""
    formatter = logging.Formatter("%(asctime)s %(levelname)-7s %(stage)-12s %(source)s: %(message)s", "%H:%M:%S")
    for handler in logging.getLogger().handlers:
        handler.addFilter(_StageFilter())
        handler.setFormatter(formatter)


@contextmanager
def stage(name: str, log: logging.Logger):
    """Tag every log line inside the block with [name]; on success, log how long the block took."""
    token = _STAGE.set(name)
    start = time.perf_counter()
    log.info("Start %s", name)
    try:
        yield
        log.info("Done in %.1f s", time.perf_counter() - start)
    finally:
        _STAGE.reset(token)
