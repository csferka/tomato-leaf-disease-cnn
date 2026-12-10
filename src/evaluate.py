"""Metrics and visualisations for the leaf CNN."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from . import config


def classification_metrics(y_true, proba) -> dict:
    """proba: (N, n_classes) softmax output. Positive class for precision/recall = 'Late blight' (index 1)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(proba).argmax(axis=1)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(config.CLASSES))))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_late_blight": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_late_blight": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_late_blight": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_healthy": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "n": int(len(y_true)),
    }


def plot_history(history: dict, save_to: Path | None = None):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, m in zip(axes, ("loss", "accuracy")):
        ax.plot(range(1, len(history[m]) + 1), history[m], label="train", color="#1f2937", marker="o", ms=3)
        ax.plot(range(1, len(history[m]) + 1), history[f"val_{m}"], label="validation", color="#2563eb", marker="o", ms=3)
        ax.set_title(m); ax.set_xlabel("epoch"); ax.grid(alpha=.25); ax.legend(frameon=False)
    fig.tight_layout()
    if save_to:
        fig.savefig(save_to, dpi=130, bbox_inches="tight")
    return fig


def plot_confusion(cm, title: str, save_to: Path | None = None):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(config.CLASS_NAMES)), config.CLASS_NAMES)
    ax.set_yticks(range(len(config.CLASS_NAMES)), config.CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=13,
                    color="white" if cm[i, j] > cm.max() / 2 else "#111827")
    fig.tight_layout()
    if save_to:
        fig.savefig(save_to, dpi=130, bbox_inches="tight")
    return fig


def plot_image_grid(images, titles, ncols: int = 6, save_to: Path | None = None, size: float = 2.1):
    n = len(images)
    if n == 0:
        return None
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(size * ncols, size * nrows + 0.3))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, img, title in zip(np.atleast_1d(axes).ravel(), images, titles):
        ax.imshow(img); ax.set_title(title, fontsize=8)
    fig.tight_layout()
    if save_to:
        fig.savefig(save_to, dpi=110, bbox_inches="tight")
    return fig


def plot_feature_maps(model, image_uint8: np.ndarray, layer_names: list[str], n_maps: int = 8,
                      save_to: Path | None = None):
    """Show the first `n_maps` channels of each requested layer for one image."""
    import keras

    extractor = keras.Model(model.inputs, [model.get_layer(n).output for n in layer_names])
    outputs = extractor.predict(image_uint8[None].astype("float32"), verbose=0)
    outputs = outputs if isinstance(outputs, list) else [outputs]
    fig, axes = plt.subplots(len(layer_names), n_maps + 1, figsize=(1.6 * (n_maps + 1), 1.75 * len(layer_names)))
    for row, (name, fmap) in enumerate(zip(layer_names, outputs)):
        axes[row, 0].imshow(image_uint8); axes[row, 0].set_title("input", fontsize=8)
        axes[row, 0].set_ylabel(f"{name}\n{fmap.shape[1]}x{fmap.shape[2]}x{fmap.shape[3]}", fontsize=8)
        for c in range(n_maps):
            axes[row, c + 1].imshow(fmap[0, :, :, c], cmap="viridis")
            axes[row, c + 1].set_title(f"map {c}", fontsize=7)
        for ax in axes[row]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    if save_to:
        fig.savefig(save_to, dpi=110, bbox_inches="tight")
    return fig
