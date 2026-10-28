"""Modelo tema do grupo: construção e espaço de busca de hiperparâmetros.

O grupo implementa duas funções:

- `build_group_model(seed, **params)`: devolve um estimador compatível com
  scikit-learn (`fit`, `predict_proba`, `classes_`, `get_params`). Sem `params`,
  usa a configuração padrão recomendada pelos autores (sistema `group_default`);
  com `params`, usa os hiperparâmetros encontrados na busca (`group_tuned`).
- `search_space(trial)`: devolve o dicionário de hiperparâmetros amostrados pelo
  Optuna. Faixas, escalas e fontes devem ser justificadas no relatório.

O estimador deve funcionar com rótulos de texto, atributos categóricos
(`pandas.Categorical`), valores ausentes, problemas multiclasse, categorias que
não apareceram no treino e predição de uma única instância. O teste de
contrato em `tests/aceitacao/test_modelo_grupo.py` verifica esses requisitos.

Ponto de partida para cada modelo tema (instale o extra indicado; ver README):

| Modelo          | Extra     | Ponto de entrada                                             |
|-----------------|-----------|--------------------------------------------------------------|
| TabPFN-3.5      | tabpfn    | tabpfn.TabPFNClassifier (ModelVersion.V3_5_FAST em CPU)      |
| TabICL v2       | tabicl    | tabicl.TabICLClassifier                                      |
| TabDPT-1.3      | tabdpt    | src.models.wrappers.TabDPTWrapper (esqueleto a completar)    |
| TabM            | baselines | pytabkit.TabM_D_Classifier                                   |
| RealMLP         | baselines | pytabkit.RealMLP_TD_Classifier                               |
| FT-Transformer  | baselines | pytabkit.FTT_D_Classifier                                    |
| xRFM            | baselines | pytabkit.XRFM_D_Classifier                                   |
| ModernNCA       | modernnca | src.models.wrappers.ModernNCAWrapper (esqueleto a completar) |
| EBM             | ebm       | interpret.glassbox.ExplainableBoostingClassifier             |
| APLR            | aplr      | aplr.APLRClassifier                                          |

Os modelos do pytabkit não aceitam valores ausentes em colunas numéricas: use
`src.models.wrappers.ImputedClassifier`, como nos baselines.
"""
from __future__ import annotations

from typing import Any

import optuna
from pytabkit import FTT_D_Classifier

from src.models.wrappers import ImputedClassifier


def build_group_model(seed: int = 42, **params: Any) -> ImputedClassifier:
    """Constrói o FT-Transformer (FTT_D_Classifier) envolvido em ImputedClassifier.

    Sem `params`, utiliza a configuração padrão (Tabela 12 de Gorishniy et al.,
    NeurIPS 2021, já embutida em FTT_D_Classifier). Com `params`, sobrescreve
    os hiperparâmetros informados.
    """
    return ImputedClassifier(FTT_D_Classifier(random_state=seed, **params))


def search_space(trial: optuna.Trial) -> dict[str, Any]:
    """Espaço de busca do FT-Transformer baseado na Tabela 13 (A) de Gorishniy et al. (2021),
    com adaptações em module_d_token (step=8) e module_residual_dropout (faixa contínua [0.0, 0.2]).
    """
    return {
        "module_n_layers": trial.suggest_int("module_n_layers", 1, 4),
        "module_d_token": trial.suggest_int("module_d_token", 64, 512, step=8),
        "module_d_ffn_factor": trial.suggest_float("module_d_ffn_factor", 2.0 / 3.0, 8.0 / 3.0),
        "module_attention_dropout": trial.suggest_float("module_attention_dropout", 0.0, 0.5),
        "module_ffn_dropout": trial.suggest_float("module_ffn_dropout", 0.0, 0.5),
        # O artigo cita {0, Uniform[0, 0.2]}, simplificamos para a faixa contínua 0.0 a 0.2
        "module_residual_dropout": trial.suggest_float("module_residual_dropout", 0.0, 0.2),
        "lr": trial.suggest_float("lr", 1e-5, 1e-3, log=True),
        "optimizer_weight_decay": trial.suggest_float(
            "optimizer_weight_decay", 1e-6, 1e-3, log=True
        ),
    }