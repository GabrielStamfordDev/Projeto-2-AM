"""Tabelas-resumo a partir de `results/test.csv` (avaliação final, `final_test`) para o relatório."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.pipeline.results import ok_results

DEFAULT_METRICS = [
    "auc_ovo",
    "accuracy",
    "g_mean",
    "cross_entropy",
    "tune_time_s",
    "fit_time_s",
    "predict_time_s",
    "total_time_s",
]


def summary_by_model(raw: pd.DataFrame, metrics: list[str] = DEFAULT_METRICS) -> pd.DataFrame:
    """Média e desvio padrão entre datasets, por sistema."""
    df = ok_results(raw)
    avail = [m for m in metrics if m in df.columns]
    by_ds = df.groupby(["model", "task_id"], as_index=False)[avail].mean()

    models = list(dict.fromkeys(by_ds["model"].tolist()))
    rows = []
    for model in models:
        sub = by_ds[by_ds["model"] == model]
        row: dict[str, float | str] = {"model": model}
        for m in avail:
            row[f"{m}_mean"] = float(sub[m].mean())
            row[f"{m}_std"] = float(sub[m].std(ddof=1)) if len(sub) > 1 else float("nan")
        rows.append(row)

    return pd.DataFrame(rows)

def per_dataset_table(raw: pd.DataFrame, metric: str = "auc_ovo") -> pd.DataFrame:
    """Tabela `dataset x sistema` com texto 'média ± desvio' da métrica entre os folds."""
    df = ok_results(raw)
    grouped = (
        df.groupby(["dataset", "model"], as_index=False)[metric]
        .agg(
            mean="mean",
            std=lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0,
        )
    )
    grouped["formatted"] = grouped.apply(
        lambda r: f"{r['mean']:.4f} ± {r['std']:.4f}", axis=1
    )
    piv = grouped.pivot(index="dataset", columns="model", values="formatted")
    piv.columns.name = None
    return piv

def export_markdown(df: pd.DataFrame, output_path: Path, floatfmt: str = ".4f") -> None:
    """Exporta uma tabela em Markdown."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(df.to_markdown(index=False, floatfmt=floatfmt), encoding="utf-8")