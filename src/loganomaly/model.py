"""A dense autoencoder over template-count vectors.

Trained on ordinary traffic only. Anything it reconstructs badly is something
it has not seen enough of, which is as close to "anomalous" as an unsupervised
detector gets. Reconstruction error is the score; there is no label to fit.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

# Keras is chatty about CPU instruction sets on import.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow import keras


@dataclass
class TrainConfig:
    bottleneck: int = 16
    hidden: int = 64
    epochs: int = 60
    batch_size: int = 32
    learning_rate: float = 1e-3
    patience: int = 8
    validation_split: float = 0.2
    seed: int = 0


def build_autoencoder(n_features: int, config: TrainConfig) -> keras.Model:
    inputs = keras.Input(shape=(n_features,))
    encoded = keras.layers.Dense(config.hidden, activation="relu")(inputs)
    encoded = keras.layers.Dense(config.bottleneck, activation="relu")(encoded)
    decoded = keras.layers.Dense(config.hidden, activation="relu")(encoded)
    # Inputs are shares of a window, so they live in [0, 1].
    outputs = keras.layers.Dense(n_features, activation="sigmoid")(decoded)

    model = keras.Model(inputs, outputs, name="log_autoencoder")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.learning_rate),
        loss="mse",
    )
    return model


def train(x: np.ndarray, config: TrainConfig | None = None):
    config = config or TrainConfig()
    keras.utils.set_random_seed(config.seed)

    model = build_autoencoder(x.shape[1], config)
    stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=config.patience,
        restore_best_weights=True,
    )
    history = model.fit(
        x, x,
        epochs=config.epochs,
        batch_size=config.batch_size,
        validation_split=config.validation_split,
        callbacks=[stopping],
        verbose=0,
    )
    return model, history


def reconstruction_error(model: keras.Model, x: np.ndarray) -> np.ndarray:
    predicted = model.predict(x, verbose=0)
    return np.mean(np.square(x - predicted), axis=1)


def threshold_from_quantile(errors: np.ndarray, quantile: float = 0.99) -> float:
    """Alert budget, not a statistical claim.

    q=0.99 on the training set means roughly one alert per hundred windows on
    traffic that looked like training. Pick it from how many alerts anyone will
    actually read.
    """
    return float(np.quantile(errors, quantile))
