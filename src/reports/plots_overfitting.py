"""Gráficos da análise de overfitting (trabalho do grupo).

Entradas produzidas apenas com dados de desenvolvimento (CV interna no treino):
`src.pipeline.overfitting.validation_curve` (ou `src.pipeline.cv_grid.cv_grid`),
`src.pipeline.overfitting.generalization_gap` e
`src.pipeline.class_errors.confusion_table` (predições de validação interna em
`results/preds_val/`, nunca predições de teste).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_validation_curve(
    curve: pd.DataFrame,
    metric: str = "auc_ovo",
    log_x: bool = False,
    output: Path | None = None,
) -> plt.Figure:
    """Curvas de treino e de validação (média e faixa de média ± 1 EP entre folds) por valor."""
    param_name = str(curve["param"].iloc[0]) if "param" in curve.columns and len(curve) else "value"
    train_col = f"{metric}_train"
    val_col = f"{metric}_val"

    stats = (
        curve.groupby("value", sort=False)
        .agg(
            tr_mean=(train_col, "mean"),
            tr_se=(train_col, lambda s: float(s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else 0.0),
            va_mean=(val_col, "mean"),
            va_se=(val_col, lambda s: float(s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else 0.0),
        )
        .reset_index()
    )

    x_vals = stats["value"].to_numpy()
    fig, ax = plt.subplots(figsize=(7, 4.5))

    ax.plot(x_vals, stats["tr_mean"], marker="o", label="Treino")
    ax.fill_between(
        x_vals,
        stats["tr_mean"] - stats["tr_se"],
        stats["tr_mean"] + stats["tr_se"],
        alpha=0.2,
    )

    ax.plot(x_vals, stats["va_mean"], marker="s", label="Validação (média ± 1 EP)")
    ax.fill_between(
        x_vals,
        stats["va_mean"] - stats["va_se"],
        stats["va_mean"] + stats["va_se"],
        alpha=0.2,
    )

    if log_x:
        ax.set_xscale("log")

    ax.set_xlabel(param_name)
    ax.set_ylabel(metric)
    ax.set_title(f"Curva de validação ({param_name})")
    ax.legend()
    fig.tight_layout()

    if output is not None:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150, bbox_inches="tight")

    return fig


def plot_generalization_gap(gap_table: pd.DataFrame, output: Path | None = None) -> plt.Figure:
    """Barras da lacuna média treino-validação por sistema, com barras de erro (gap_std)."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    models = gap_table["model"].astype(str).tolist()
    means = gap_table["gap_mean"].to_numpy(dtype=float)
    stds = np.nan_to_num(gap_table["gap_std"].to_numpy(dtype=float), nan=0.0)

    ax.bar(models, means, yerr=stds, capsize=4, alpha=0.85)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Sistema")
    ax.set_ylabel("Lacuna de generalização (treino - validação)")
    ax.set_title("Lacuna de generalização por sistema")
    fig.tight_layout()

    if output is not None:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150, bbox_inches="tight")

    return fig


def plot_confusion(table: pd.DataFrame, output: Path | None = None) -> plt.Figure:
    """Mapa de calor da matriz de confusão (formato de `confusion_table`), com os valores anotados."""
    fig, ax = plt.subplots(figsize=(6, 5))
    mat = table.to_numpy(dtype=float)
    im = ax.imshow(mat, cmap="Blues", aspect="auto")
    fig.colorbar(im, ax=ax)

    classes_row = [str(c) for c in table.index]
    classes_col = [str(c) for c in table.columns]
    ax.set_xticks(range(len(classes_col)), labels=classes_col)
    ax.set_yticks(range(len(classes_row)), labels=classes_row)
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe verdadeira")
    title = table.attrs.get("title", "Matriz de confusão (validação interna)")
    ax.set_title(title)

    is_int = np.all(np.equal(np.mod(mat, 1), 0))
    thresh = (mat.max() + mat.min()) / 2.0 if mat.size else 0.0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val_str = f"{int(mat[i, j])}" if is_int else f"{mat[i, j]:.2f}"
            color = "white" if mat[i, j] > thresh else "black"
            ax.text(j, i, val_str, ha="center", va="center", color=color)

    fig.tight_layout()
    if output is not None:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150, bbox_inches="tight")

    return fig