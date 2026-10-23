"""Comparação descritiva dos sistemas sobre os datasets selecionados (trabalho do grupo).

Entrada: a avaliação final (`results/test.csv`, gerada uma única vez por
`final_test` após o congelamento do protocolo). A unidade de comparação é o
DATASET: cada sistema recebe uma medida por dataset, a média dos 3 folds
externos oficiais (`src.pipeline.results.per_dataset`, que também aplica a regra
de completude). Os folds de um mesmo dataset não são tratados como observações
independentes.

A comparação é puramente descritiva: contagens de vitórias, empates e derrotas,
postos médios e diferenças médias. Não há testes de hipótese nem intervalos de
confiança; as conclusões do relatório devem ser formuladas como descrição do
comportamento observado nos datasets escolhidos, não como generalização. A
análise não retroalimenta o modelo, o espaço de busca nem a seleção de datasets.

Todas as funções recebem `higher_is_better`: verdadeiro para AUC, acurácia e
G-Mean; falso para entropia cruzada e tempos (ver
`src.pipeline.evaluate.HIGHER_IS_BETTER`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.pipeline.results import ok_results, per_dataset

DEFAULT_SYSTEM = "group_default"
TUNED_SYSTEM = "group_tuned"


def wins_ties_losses(
    table: pd.DataFrame,
    reference: str,
    higher_is_better: bool = True,
    tolerance: float = 0.0,
) -> pd.DataFrame:
    """Vitórias, empates e derrotas do sistema de referência contra cada outro, dataset a dataset."""
    if reference not in table.columns:
        raise ValueError(f"Sistema de referência {reference!r} não está nas colunas de table.")

    ref_vals = table[reference].to_numpy(dtype=float)
    rows = []

    for col in table.columns:
        if col == reference:
            continue
        other_vals = table[col].to_numpy(dtype=float)
        d = (ref_vals - other_vals) if higher_is_better else (other_vals - ref_vals)

        ties = int(np.sum(np.abs(d) <= tolerance))
        wins = int(np.sum(d > tolerance))
        losses = int(np.sum(d < -tolerance))
        mean_diff = float(np.mean(d)) if len(d) > 0 else float("nan")
        std_diff = float(np.std(d, ddof=1)) if len(d) > 1 else float("nan")

        rows.append(
            {
                "reference": reference,
                "other": col,
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "mean_diff": mean_diff,
                "std_diff": std_diff,
            }
        )

    return pd.DataFrame(
        rows,
        columns=["reference", "other", "wins", "ties", "losses", "mean_diff", "std_diff"],
    )


def mean_rank_per_dataset(table: pd.DataFrame, higher_is_better: bool = True) -> pd.DataFrame:
    """Resumo, por sistema, dos postos obtidos em cada dataset."""
    # Em cada linha (dataset), ranqueia os sistemas (1 = melhor, empates = posto médio)
    ranks = table.rank(axis=1, ascending=not higher_is_better, method="average")
    best_vals = table.max(axis=1) if higher_is_better else table.min(axis=1)
    is_first = table.eq(best_vals, axis=0)

    rows = []
    for col in table.columns:
        col_ranks = ranks[col].to_numpy(dtype=float)
        rows.append(
            {
                "model": str(col),
                "mean_rank": float(np.mean(col_ranks)),
                "std_rank": float(np.std(col_ranks, ddof=1)) if len(col_ranks) > 1 else float("nan"),
                "n_first": int(is_first[col].sum()),
            }
        )

    return (
        pd.DataFrame(rows, columns=["model", "mean_rank", "std_rank", "n_first"])
        .sort_values("mean_rank", ascending=True, kind="mergesort")
        .reset_index(drop=True)
    )


def ablation_table(
    raw: pd.DataFrame, metric: str = "auc_ovo", higher_is_better: bool = True
) -> pd.DataFrame:
    """Configuração padrão vs. com busca de hiperparâmetros do modelo do grupo, por dataset."""
    models = [DEFAULT_SYSTEM, TUNED_SYSTEM]
    tbl = per_dataset(raw, metric=metric, models=models).sort_index()

    diff = (
        tbl[TUNED_SYSTEM] - tbl[DEFAULT_SYSTEM]
        if higher_is_better
        else tbl[DEFAULT_SYSTEM] - tbl[TUNED_SYSTEM]
    )
    outcome = np.where(diff > 0, "win", np.where(diff < 0, "loss", "tie"))

    df_ok = ok_results(raw)
    tuned_ok = df_ok[
        (df_ok["model"] == TUNED_SYSTEM) & (df_ok["task_id"].isin(tbl.index))
    ]
    tune_times = tuned_ok.groupby("task_id")["tune_time_s"].mean()

    out = pd.DataFrame(
        {
            DEFAULT_SYSTEM: tbl[DEFAULT_SYSTEM].astype(float),
            TUNED_SYSTEM: tbl[TUNED_SYSTEM].astype(float),
            "diff": diff.astype(float),
            "outcome": outcome,
            "tune_time_s": tune_times.reindex(tbl.index).astype(float),
        },
        index=tbl.index,
    )
    out.index.name = "task_id"
    return out


def ablation_summary(ablation: pd.DataFrame) -> dict[str, float | int]:
    """Resumo da ablação sobre os datasets."""
    return {
        "n_datasets": len(ablation),
        "mean_default": float(ablation[DEFAULT_SYSTEM].mean()),
        "mean_tuned": float(ablation[TUNED_SYSTEM].mean()),
        "mean_diff": float(ablation["diff"].mean()),
        "wins": int((ablation["outcome"] == "win").sum()),
        "ties": int((ablation["outcome"] == "tie").sum()),
        "losses": int((ablation["outcome"] == "loss").sum()),
        "mean_tune_time_s": float(ablation["tune_time_s"].mean()),
    }