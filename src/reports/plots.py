"""Gráficos para o relatório: distribuição por sistema e custo versus desempenho."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.pipeline.evaluate import HIGHER_IS_BETTER
from src.pipeline.results import ok_results


def boxplot_by_model(
    table: pd.DataFrame, metric: str = "auc_ovo", output: Path | None = None
) -> plt.Figure:
    """Boxplot da métrica por sistema (um ponto por dataset), ordenado pela mediana."""
    higher = HIGHER_IS_BETTER.get(metric, True)
    order = table.median(axis=0).sort_values(ascending=not higher).index.tolist()
    long_df = table.melt(var_name="model", value_name=metric)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.boxplot(data=long_df, x="model", y=metric, order=order, ax=ax, width=0.5)
    sns.stripplot(
        data=long_df, x="model", y=metric, order=order, ax=ax, color="black", alpha=0.6, jitter=0.1
    )
    ax.set_xlabel("Sistema")
    ax.set_ylabel(metric)
    ax.set_title(f"Distribuição de {metric} por sistema")
    fig.tight_layout()

    if output is not None:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150, bbox_inches="tight")

    return fig


def cost_vs_performance(
    raw: pd.DataFrame,
    metric: str = "auc_ovo",
    time_col: str = "total_time_s",
    output: Path | None = None,
) -> plt.Figure:
    """Tempo mediano por fold (escala log) versus métrica média, um ponto por sistema."""
    df = ok_results(raw)
    by_ds = df.groupby(["model", "task_id"], as_index=False)[[metric, time_col]].mean()
    agg = (
        by_ds.groupby("model", as_index=False)
        .agg(metric_mean=(metric, "mean"), time_median=(time_col, "median"))
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(agg["time_median"], agg["metric_mean"], s=70)
    for _, row in agg.iterrows():
        ax.annotate(
            str(row["model"]),
            (float(row["time_median"]), float(row["metric_mean"])),
            xytext=(5, 5),
            textcoords="offset points",
        )

    ax.set_xscale("log")
    ax.set_xlabel(f"Tempo mediano por fold ({time_col}, escala log)")
    ax.set_ylabel(f"Média de {metric}")
    ax.set_title("Custo computacional vs. desempenho")
    fig.tight_layout()

    if output is not None:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150, bbox_inches="tight")

    return fig