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
