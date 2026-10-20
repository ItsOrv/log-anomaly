import numpy as np
import pytest

from loganomaly.inject import inject, label_windows
from loganomaly.model import (
    TrainConfig,
    build_autoencoder,
    reconstruction_error,
    threshold_from_quantile,
    train,
)
from loganomaly.templates import mine_templates, to_template
from loganomaly.windows import WindowSpec, vectorise


def make_log(n=2000):
    lines = []
