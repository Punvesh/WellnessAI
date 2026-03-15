"""Model definition for the emotion detection demo."""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models


def create_model(
    input_timesteps: int = 40,
    feature_dims: int = 1,
    num_classes: int = 8,
) -> tf.keras.Model:
    """Builds a lightweight CNN + LSTM network for MFCC inputs."""
    model = models.Sequential(name="emotion_cnn_lstm")
    model.add(
        layers.Conv1D(
            filters=64,
            kernel_size=3,
            activation="relu",
            input_shape=(input_timesteps, feature_dims),
            padding="same",
        )
    )
    model.add(layers.MaxPooling1D(pool_size=2))
    model.add(layers.Conv1D(filters=64, kernel_size=3, activation="relu", padding="same"))
    model.add(layers.Dropout(0.3))
    model.add(layers.LSTM(64))
    model.add(layers.Dense(32, activation="relu"))
    model.add(layers.Dropout(0.3))
    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


if __name__ == "__main__":
    model = create_model()
    model.summary()
