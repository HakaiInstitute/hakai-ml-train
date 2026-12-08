import warnings

import lightning.pytorch as pl
import pytest
import torch
from lightning.pytorch.loggers import Logger
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore", ".*does not have many workers.*")
warnings.filterwarnings("ignore", ".*on_epoch=True.*")


class MetricCaptureLogger(Logger):
    """Records the last value of every metric sent to the logger."""

    def __init__(self):
        super().__init__()
        self.metrics: dict[str, float] = {}

    @property
    def name(self):
        return "capture"

    @property
    def version(self):
        return 0

    def log_hyperparams(self, params, *args, **kwargs):
        pass

    def log_metrics(self, metrics, step=None):
        self.metrics.update(metrics)


def make_loader(labels: torch.Tensor, channels: int = 3) -> DataLoader:
    """A loader of random images paired with the given (N, H, W) labels."""
    n, h, w = labels.shape
    images = torch.rand(n, channels, h, w)
    return DataLoader(TensorDataset(images, labels), batch_size=2)


@pytest.fixture
def run_all_phases():
    """Fit (train + val) and test a model for one tiny epoch; return logged metrics."""

    def run(model: pl.LightningModule, labels: torch.Tensor) -> dict[str, float]:
        logger = MetricCaptureLogger()
        trainer = pl.Trainer(
            max_epochs=1,
            accelerator="cpu",
            logger=logger,
            log_every_n_steps=1,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        loader = make_loader(labels)
        trainer.fit(model, train_dataloaders=loader, val_dataloaders=loader)
        trainer.test(model, dataloaders=loader)
        logger.metrics.pop("epoch", None)
        return logger.metrics

    return run
