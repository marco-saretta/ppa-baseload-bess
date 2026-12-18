import logging

from omegaconf import DictConfig

from .data_ops import DataExporter, DataLoader, DataPreprocessor, DataVisualizer
from .model import Model
from .utils.logger import setup_logging, stage

log = logging.getLogger(__name__)


class Runner:
    def __init__(self, cfg: DictConfig) -> None:
        setup_logging()  # [stage] tag on Hydra's console and main.log
        self.cfg = cfg
        self.data = None
        self.model = None

    def run(self):
        self.preprocess()
        self.load_data()
        self.build_model()
        self.solve_model()
        self.export_data()
        self.visualize_data()

    def preprocess(self):
        with stage("preprocess", log):
            DataPreprocessor(self.cfg).run()

    def load_data(self):
        with stage("load", log):
            self.data = DataLoader(self.cfg)
            self.data.run()

    def build_model(self):
        if self.data is None:
            raise RuntimeError("build_model() needs data: call load_data() first")
        with stage("build", log):
            self.model = Model(self.cfg, self.data)
            self.model.build_model()

    def solve_model(self):
        with stage("solve", log):
            self.model.solve()

    def export_data(self):
        with stage("export", log):
            self.exporter = DataExporter(self.cfg, self.model)
            self.exporter.run()

    def visualize_data(self):
        with stage("visualize", log):
            self.visualizer = DataVisualizer(self.cfg, self.model)
