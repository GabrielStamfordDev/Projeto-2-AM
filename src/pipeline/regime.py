"""Análise dos resultados por regime de dataset."""

from __future__ import annotations

import pandas as pd

from data.load_tabarena import catalog

CAT_SHARE_THRESHOLD = 0.25
REGIME_COLUMNS = ["regime_size", "problem", "regime_cat_share", "regime_missing"]


def regime_metadata(task_ids: list[int] | None = None) -> pd.DataFrame:
    """Metadados com as colunas de regime para os task IDs indicados."""
    df = catalog()
    if task_ids is not None:
        df = df[df["task_id"].isin(task_ids)]
    df = df.copy()
    df["regime_cat_share"] = (df["cat_share"] >= CAT_SHARE_THRESHOLD).map(
        {True: "high", False: "low"}
    )
    df["regime_missing"] = df["has_missing"].map({True: "yes", False: "no"})
    return df[["task_id", "name", "n_samples", *REGIME_COLUMNS]]


def aggregate_by_regime(
    table: pd.DataFrame,
    metadata: pd.DataFrame,
    regime_col: str,
) -> pd.DataFrame:
    """Média, desvio padrão amostral (ddof = 1) e número de datasets por (valor do regime, sistema)."""
    if regime_col not in REGIME_COLUMNS:
        raise ValueError(f"Coluna de regime inválida: {regime_col!r}. Use uma de {REGIME_COLUMNS}.")

    long_df = (
        table.reset_index()
        .melt(id_vars=["task_id"], var_name="model", value_name="score")
        .merge(metadata[["task_id", regime_col]], on="task_id", how="inner")
    )

    out = (
        long_df.groupby([regime_col, "model"], as_index=False)
        .agg(
            mean=("score", "mean"),
            std=("score", lambda s: float(s.std(ddof=1)) if len(s) > 1 else float("nan")),
            n_datasets=("task_id", "nunique"),
        )
    )
    out["n_datasets"] = out["n_datasets"].astype(int)
    return out[[regime_col, "model", "mean", "std", "n_datasets"]]


def rank_by_regime(
    table: pd.DataFrame, metadata: pd.DataFrame, regime_col: str, higher_is_better: bool = True
) -> pd.DataFrame:
    """Posto médio dos sistemas dentro de cada valor do regime."""
    if regime_col not in REGIME_COLUMNS:
        raise ValueError(f"Coluna de regime inválida: {regime_col!r}. Use uma de {REGIME_COLUMNS}.")

    ranks = table.rank(axis=1, ascending=not higher_is_better, method="average")
    ranks.index.name = "task_id"
    agg = aggregate_by_regime(ranks, metadata, regime_col)
    return agg.rename(columns={"mean": "mean_rank", "std": "std_rank"})