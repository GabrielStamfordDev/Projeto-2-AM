"""Análise de overfitting por validação cruzada no TREINO (trabalho do grupo).

Todas as funções operam exclusivamente sobre dados de desenvolvimento: o treino
de um fold externo e as partições da CV interna. O teste dos folds externos não
participa de nenhum estudo; ele só é usado uma vez, em `src.pipeline.final_test`.

- `generalization_gap`: lacuna treino-validação por sistema, a partir de
  `results/validation.csv` e `results/validation_train.csv` (`run_validation`);
- `validation_curve`: curva de complexidade (métricas de treino e de validação
  em função de um hiperparâmetro) sobre folds INTERNOS informados;
- `select_complexity`: escolha do valor do hiperparâmetro pela melhor média ou
  pela regra de 1 erro padrão (Breiman et al., 1984; Hastie, Tibshirani e
  Friedman, 2009, Seção 7.10).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import pandas as pd

from src.pipeline.evaluate import METRICS, compute_metrics

# Colunas que podem identificar uma avaliação; o pareamento usa as presentes nos dois arquivos.
PAIR_KEYS = ["task_id", "dataset", "repeat", "fold", "inner_fold", "model"]
GAP_COLUMNS = ["model", "n_folds", "train_mean", "val_mean", "gap_mean", "gap_std"]


def generalization_gap(
    raw: pd.DataFrame,
    raw_train: pd.DataFrame,
    metric: str = "auc_ovo",
    higher_is_better: bool = True,
) -> pd.DataFrame:
    """Lacuna de generalização (treino menos validação) por sistema."""
    val_df = raw[raw["status"] == "ok"].copy() if "status" in raw.columns else raw.copy()
    tr_df = (
        raw_train[raw_train["status"] == "ok"].copy()
        if "status" in raw_train.columns
        else raw_train.copy()
    )

    common_keys = [k for k in PAIR_KEYS if k in val_df.columns and k in tr_df.columns]
    val_df = val_df.drop_duplicates(subset=common_keys, keep="last")
    tr_df = tr_df.drop_duplicates(subset=common_keys, keep="last")

    merged = pd.merge(
        tr_df[[*common_keys, metric]].rename(columns={metric: "train_val_metric"}),
        val_df[[*common_keys, metric]].rename(columns={metric: "val_metric"}),
        on=common_keys,
        how="inner",
    )

    if merged.empty:
        return pd.DataFrame(columns=GAP_COLUMNS)

    if higher_is_better:
        merged["gap"] = merged["train_val_metric"] - merged["val_metric"]
    else:
        merged["gap"] = merged["val_metric"] - merged["train_val_metric"]

    grouped = (
        merged.groupby("model", as_index=False)
        .agg(
            n_folds=("gap", "count"),
            train_mean=("train_val_metric", "mean"),
            val_mean=("val_metric", "mean"),
            gap_mean=("gap", "mean"),
            gap_std=("gap", lambda s: float(s.std(ddof=1)) if len(s) > 1 else float("nan")),
        )
        .sort_values("gap_mean", ascending=False)
        .reset_index(drop=True)
    )
    grouped["n_folds"] = grouped["n_folds"].astype(int)
    return grouped[GAP_COLUMNS]


def validation_curve(
    factory: Callable[..., Any],
    param: str,
    values: Iterable[Any],
    X: pd.DataFrame,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    seed: int = 42,
) -> pd.DataFrame:
    """Curva de validação de um hiperparâmetro de complexidade sobre folds INTERNOS."""
    folds_list = list(folds)
    if len(folds_list) < 2:
        raise ValueError("São exigidos pelo menos 2 folds internos para validation_curve.")

    y_arr = np.asarray(y)
    rows: list[dict[str, Any]] = []

    for val in values:
        for fold_idx, (tr_idx, va_idx) in enumerate(folds_list):
            est = factory(seed, **{param: val})
            X_tr, y_tr = X.iloc[tr_idx], y_arr[tr_idx]
            X_va, y_va = X.iloc[va_idx], y_arr[va_idx]

            est.fit(X_tr, y_tr)
            classes = np.asarray(est.classes_)

            proba_tr = np.asarray(est.predict_proba(X_tr))
            proba_va = np.asarray(est.predict_proba(X_va))

            metrics_tr = compute_metrics(y_tr, proba_tr, classes)
            metrics_va = compute_metrics(y_va, proba_va, classes)

            row: dict[str, Any] = {
                "param": param,
                "value": val,
                "fold": fold_idx,
                "n_train": len(tr_idx),
                "n_val": len(va_idx),
            }
            for m in METRICS:
                row[f"{m}_train"] = metrics_tr[m]
                row[f"{m}_val"] = metrics_va[m]
            rows.append(row)

    return pd.DataFrame(rows)


def select_complexity(
    curve: pd.DataFrame,
    metric: str = "auc_ovo",
    rule: str = "1se",
    simpler_is_lower: bool = True,
    higher_is_better: bool = True,
):
    """Escolhe o valor do hiperparâmetro a partir de uma curva de validação."""
    if rule not in ("best", "1se"):
        raise ValueError(f"Regra inválida: {rule}. Use 'best' ou '1se'.")

    val_col = f"{metric}_val"
    if val_col not in curve.columns:
        raise ValueError(f"Coluna '{val_col}' não encontrada na curva.")

    # Preserva os valores originais (e seus tipos escalares Python)
    unique_values = list(dict.fromkeys(curve["value"].tolist()))
    stats: list[dict[str, Any]] = []

    for v in unique_values:
        sub = curve[curve["value"] == v][val_col].to_numpy(dtype=float)
        n_folds = len(sub)
        if n_folds < 2:
            raise ValueError(f"O valor {v!r} possui {n_folds} fold(s); são exigidos pelo menos 2.")
        mean_val = float(np.mean(sub))
        se_val = float(np.std(sub, ddof=1) / np.sqrt(n_folds))
        stats.append({"value": v, "mean": mean_val, "se": se_val})

    # Ordena do mais simples para o mais complexo para garantir que empates escolham o mais simples
    stats.sort(key=lambda d: d["value"], reverse=not simpler_is_lower)

    # Encontra o melhor valor (como stats já está em ordem de simplicidade, > / < estrito preserva o mais simples em empate exato)
    best_item = stats[0]
    for item in stats[1:]:
        if higher_is_better:
            if item["mean"] > best_item["mean"]:
                best_item = item
        else:
            if item["mean"] < best_item["mean"]:
                best_item = item

    if rule == "best":
        return best_item["value"]

    # Regra de 1 erro padrão ("1se") com tolerância de 1e-12
    tol = 1e-12
    if higher_is_better:
        threshold = best_item["mean"] - best_item["se"] - tol
        candidates = [item for item in stats if item["mean"] >= threshold]
    else:
        threshold = best_item["mean"] + best_item["se"] + tol
        candidates = [item for item in stats if item["mean"] <= threshold]

    # Como `stats` já foi ordenado do mais simples ao mais complexo, o primeiro candidato é o mais simples!
    return candidates[0]["value"]