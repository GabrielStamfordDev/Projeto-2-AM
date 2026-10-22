"""Erros por classe: matriz de confusão e recall por classe (trabalho do grupo).

Entradas no mesmo formato das predições de validação interna gravadas por
`run_validation` em `results/preds_val/` (o estudo usa somente validação, nunca
predições de teste): rótulos verdadeiros, matriz de probabilidades `y_proba`
(n x n_classes) e `classes` na ordem das colunas.
A classe prevista é `classes[argmax(y_proba)]` (empate: a primeira coluna).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def confusion_table(
    y_true: np.ndarray, y_proba: np.ndarray, classes: np.ndarray, normalize: bool = False
) -> pd.DataFrame:
    """Matriz de confusão como DataFrame.

    Linhas: classe verdadeira (índice com nome "verdadeira"); colunas: classe
    prevista (nome "prevista"); ambas na ordem de `classes`, incluindo classes
    sem instâncias. Sem normalização, contagens inteiras. Com `normalize=True`,
    cada linha é dividida pelo seu total (a diagonal passa a ser o recall da
    classe); linhas sem instâncias ficam com zeros.
    """
    y_true_arr = np.asarray(y_true)
    y_proba_arr = np.asarray(y_proba)
    classes_arr = np.asarray(classes)

    # Classe prevista pelo argmax na ordem de classes (np.argmax escolhe o primeiro índice em empates)
    y_pred = classes_arr[np.argmax(y_proba_arr, axis=1)] if len(y_proba_arr) > 0 else np.array([], dtype=classes_arr.dtype)

    # Garante que todas as classes apareçam na ordem exata de `classes`, mesmo sem instâncias
    cat_true = pd.Categorical(y_true_arr, categories=classes_arr, ordered=True)
    cat_pred = pd.Categorical(y_pred, categories=classes_arr, ordered=True)

    df = pd.crosstab(
        cat_true,
        cat_pred,
        rownames=["verdadeira"],
        colnames=["prevista"],
        dropna=False,
    )
    # Converte o índice e as colunas para os valores originais de `classes` mantendo os nomes
    df.index = pd.Index(classes_arr, name="verdadeira")
    df.columns = pd.Index(classes_arr, name="prevista")

    if not normalize:
        return df.astype(int)

    row_sums = df.sum(axis=1)
    norm_df = df.astype(float).div(row_sums.where(row_sums != 0, 1.0), axis=0)
    return norm_df


def recall_per_class(y_true: np.ndarray, y_proba: np.ndarray, classes: np.ndarray) -> pd.DataFrame:
    """Recall de cada classe: acertos da classe / instâncias da classe.

    Returns:
        DataFrame com colunas class, support (instâncias verdadeiras da classe) e
        recall (NaN quando support = 0), uma linha por classe na ordem de `classes`.
    """
    counts = confusion_table(y_true, y_proba, classes, normalize=False)
    support = counts.sum(axis=1).to_numpy(dtype=int)
    correct = np.diag(counts.to_numpy(dtype=float))
    recall = np.where(support > 0, correct / support, np.nan)

    return pd.DataFrame(
        {
            "class": list(classes),
            "support": support,
            "recall": recall,
        }
    )