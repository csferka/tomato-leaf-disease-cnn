"""A small CNN built from scratch (no pre-trained weights)."""
from __future__ import annotations

import keras
from keras import layers

from . import config


def build_cnn(
    img_size: int = config.IMG_SIZE,
    n_classes: int = len(config.CLASSES),
    filters: tuple[int, ...] = config.CONV_FILTERS,
    dense_units: int = config.DENSE_UNITS,
    dropout_rate: float = config.DROPOUT_RATE,
    learning_rate: float = config.LEARNING_RATE,
) -> keras.Model:
    """
    Input (H, W, 3) uint8-range values 0..255
      -> Rescaling(1/255)                         : pixels to [0, 1]  (normalisation lives IN the model)
      -> [Conv2D(f, 3x3, ReLU, 'same') -> MaxPooling2D(2x2)] for each f in `filters`
      -> GlobalAveragePooling2D                   : one number per feature map
      -> Dropout -> Dense(ReLU) -> Dense(n_classes, softmax)
    """
    inputs = keras.Input(shape=(img_size, img_size, 3), name="image")
    x = layers.Rescaling(1.0 / 255, name="rescale_0_1")(inputs)
    for i, f in enumerate(filters, start=1):
        x = layers.Conv2D(f, (3, 3), padding="same", activation="relu", name=f"conv{i}")(x)
        x = layers.MaxPooling2D((2, 2), name=f"pool{i}")(x)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    x = layers.Dense(dense_units, activation="relu", name="dense")(x)
    outputs = layers.Dense(n_classes, activation="softmax", name="class_probabilities")(x)
    model = keras.Model(inputs, outputs, name="leaf_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",   # labels are integers 0..n_classes-1
        metrics=["accuracy"],
    )
    return model


def callbacks(patience: int = config.EARLY_STOPPING_PATIENCE):
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
    ]
