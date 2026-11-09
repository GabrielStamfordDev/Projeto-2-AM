# Declarações a priori — Grupo 6 (FT-Transformer)

Este arquivo registra as decisões que o Grupo 6 fixa antes de qualquer resultado experimental, em conformidade com o protocolo da disciplina IF699 (2026.2).

## 1. Modelo tema, wrapper e configuração padrão

- **Modelo, pacote e extra:** FT-Transformer (*Feature Tokenizer + Transformer*, Gorishniy et al., NeurIPS 2021), implementado via `pytabkit.FTT_D_Classifier` (`pytabkit>=1.7.3,<1.8`, `torch>=2.10,<2.14`), instalado por meio do extra `baselines` do `pyproject.toml`.
- **Wrapper e pré-processamento:** Envolvido por `src.models.wrappers.ImputedClassifier`. Como `FTT_D_Classifier` não aceita valores ausentes (`NaN`) em atributos numéricos, o `ImputedClassifier` calcula a mediana de cada atributo numérico exclusivamente no conjunto de treino dentro de `fit(X, y)`, preenche os valores ausentes com essa mediana e adiciona uma coluna indicadora binária (`<coluna>__ausente`) para toda coluna numérica que apresente ausência no treino. As transformações internas do `FTT_D_Classifier` (codificação de variáveis categóricas e normalização/quantis de variáveis numéricas) também são ajustadas estritamente dentro de `fit`.
- **Configuração padrão (`group_default`):** Utiliza a configuração padrão recomendada pelos autores na Tabela 12 (Apêndice E.2) de Gorishniy et al. (2021) e embutida em `FTT_D_Classifier` quando chamado sem argumentos extras:
  - `module_n_layers` (Layer count) = `3`
  - `module_d_token` (Feature embedding size) = `192`
  - `module_n_heads` (Head count) = `8`
  - `module_activation` = `'reglu'`, `module_d_ffn_factor` (FFN size factor) = `4/3` ($\approx 1.333$)
  - `module_attention_dropout` = `0.2`
  - `module_ffn_dropout` = `0.1`
  - `module_residual_dropout` = `0.0`
  - `module_prenormalization` = `True`, `module_token_bias` = `True`, `module_initialization` = `'kaiming'`
  - Otimizador = `'adamw'`, `lr` = `1e-4`, `optimizer_weight_decay` = `1e-5`

## 2. Espaço de busca (`search_space` em `src/models/group_model.py`)

Baseado na Tabela 13 — Conjunto (A) (Apêndice E.2, pág. 18) do artigo original de Gorishniy et al. (2021), com duas adaptações técnicas de implementação para compatibilidade com o `pytabkit` e com a assinatura determinística do Optuna:
1. `module_d_token` discretizado em passo 8 (`step=8`) no intervalo `[64, 512]` para garantir divisibilidade exata pelo número fixo de cabeças de atenção (`module_n_heads = 8`);
2. `module_residual_dropout` amostrado diretamente na distribuição uniforme contínua `[0.0, 0.2]`, simplificando a distribuição mista `{0.0, Uniform[0.0, 0.2]}` descrita no artigo original para evitar parâmetros condicionais auxiliares no amostrador TPE e em `search_space_signature`.

| Hiperparâmetro | Tipo | Faixa | Escala | Fonte / Adaptação |
|---|---|---|---|---|
| `module_n_layers` | inteiro | `[1, 4]` | linear | Gorishniy et al. (2021), Tabela 13 (A) |
| `module_d_token` | inteiro (passo 8) | `[64, 512]` (`step=8`) | linear | Gorishniy et al. (2021), Tabela 13 (A) (adaptado com `step=8` para `n_heads=8`) |
| `module_d_ffn_factor` | real | `[2/3, 8/3]` | linear | Gorishniy et al. (2021), Tabela 13 (A) |
| `module_attention_dropout` | real | `[0.0, 0.5]` | linear | Gorishniy et al. (2021), Tabela 13 (A) |
| `module_ffn_dropout` | real | `[0.0, 0.5]` | linear | Gorishniy et al. (2021), Tabela 13 (A) |
| `module_residual_dropout` | real | `[0.0, 0.2]` | linear | Adaptado de Gorishniy et al. (2021), Tabela 13 (A) (`{0, U[0, 0.2]}` $\to$ `U[0.0, 0.2]`) |
| `lr` | real | `[1e-5, 1e-3]` | log | Gorishniy et al. (2021), Tabela 13 (A) |
| `optimizer_weight_decay` | real | `[1e-6, 1e-3]` | log | Gorishniy et al. (2021), Tabela 13 (A) |

As faixas não usam os resultados por dataset do leaderboard do TabArena nem os runs e avaliações publicados no OpenML para essas tasks.

## 3. Seleção dos datasets

- **Arquivo:** `data/selecao_datasets.txt`, aprovado por `uv run python -m src.pipeline.check_selection`.
- **Critérios:** Foram selecionados 12 datasets (4 por regime de tamanho: pequeno, médio e grande) utilizando exclusivamente os metadados estruturais do catálogo (`data/tabarena_v01_classificacao.csv`), garantindo cobertura em todas as dimensões da análise por regime:
  1. **Pequeno ($n < 2.500$):** `363684` (`Marketing_Campaign`), `363674` (`hazelnut-spread-contaminant-detection`), `363685` (`maternal_health_risk`, multiclasse) e `363626` (`credit-g`).
  2. **Médio ($2.500 \le n < 10.000$):** `363623` (`churn`), `363689` (`NATICUSdroid`), `363704` (`students_dropout_and_academic_success`, multiclasse) e `363694` (`polish_companies_bankruptcy`, com ausentes).
  3. **Grande ($n \ge 10.000$):** `363618` (`bank-marketing`), `363676` (`heloc`), `363712` (`jm1`, com ausentes) e `363679` (`HR_Analytics_Job_Change_of_Data_Scientists`, com ausentes).
  - **Controle de custo computacional:** Evitaram-se datasets com número extremo de atributos ($p > 1.600$, como `Bioresponse` e `hiva_agnostic`) devido à complexidade quadrática $O(p^2)$ do Multi-Head Self-Attention no FT-Transformer, bem como datasets acima de 50.000 instâncias no regime grande (como `SDSS17`, $n = 78.053$), conforme recomendação da Seção 2.2 e da Seção 5 do enunciado.

## 4. Subconjunto de datasets dos estudos

Os estudos diagnósticos por validação cruzada interna (sensibilidade, estudo específico e curvas de complexidade/overfitting) serão executados no treino do fold externo **`OUTER_FOLD = 0`** sobre **3 datasets representativos (1 por regime de tamanho)**:
- **Regime Pequeno:** `363674` (`hazelnut-spread-contaminant-detection`, $n = 2.400$, $p = 30$, $0$ categóricos, binário balanceado: $1.200$ vs. $1.200$)
- **Regime Médio:** `363623` (`churn`, $n = 5.000$, $p = 19$, $4$ categóricos, binário desbalanceado: $707$ vs. $4.293$)
- **Regime Grande:** `363676` (`heloc`, $n = 10.459$, $p = 23$, $0$ categóricos, binário quase balanceado: $5.000$ vs. $5.459$)

**Justificativa a priori da escolha do subconjunto:**
1. **Isolamento do efeito do tamanho amostral ($n$) entre regimes:** Os três datasets possuem dimensionalidade de atributos semelhante e moderada ($p \in \{19, 23, 30\}$), permitindo comparar a evolução das curvas de complexidade e do compromisso viés-variância do pequeno ($n = 2.400$) ao grande porte ($n = 10.459$) sem confundir o efeito do número de instâncias $n$ com variações bruscas na largura da sequência de tokens $p$.
2. **Viabilidade computacional nas grades profundas de atenção:** Como a curva de complexidade avalia `module_n_layers` até $6$ blocos Transformer em 3 folds internos, manter $p \le 30$ evita o gargalo quadrático $\mathcal{O}(p^2)$ da autoatenção multi-cabeça que ocorreria em bases de maior dimensionalidade do catálogo (como `NATICUSdroid`, $p = 86$, ou `polish_companies_bankruptcy`, $p = 64$), mantendo o tempo de execução compatível com CPU.
3. **Contraste de balanceamento de classes e tipos de atributos para a análise de erros por classe:** A combinação contrasta bases balanceadas puramente numéricas (`363674` e `363676`) com uma base heterogênea (numérica + categórica) e fortemente desbalanceada (`363623` / `churn`, na qual a classe minoritária representa apenas $\approx 14{,}1\%$ das instâncias), oferecendo condições ideais para investigar a degradação de *recall* em classes raras e seu reflexo no G-Mean versus AUC OvO (Seção 4 do Notebook 05).

## 5. Grades dos estudos e sentido de simplicidade

| Estudo | Hiperparâmetro | Grade de valores | Sentido de simplicidade |
|---|---|---|---|
| Curva de complexidade do modelo tema (Overfitting - Notebook 05) | `module_n_layers` | `[1, 2, 3, 4, 5, 6]` | menor é mais simples (`simpler_is_lower = True`) |
| Curva de complexidade do LightGBM (Overfitting - Notebook 05) | `num_leaves` | `[2, 4, 8, 16, 32, 64, 128]` | menor é mais simples (`simpler_is_lower = True`) |
| Estudo de sensibilidade 1 (Notebook 03) | `module_attention_dropout` | `[0.0, 0.1, 0.2, 0.3, 0.4, 0.5]` | maior é mais simples (`simpler_is_lower = False`, mais regularização) |
| Estudo de sensibilidade 2 (Notebook 03) | `lr` | `[1e-5, 3e-5, 1e-4, 3e-4, 1e-3]` | menor é mais simples (`simpler_is_lower = True`) |
| Estudo específico do modelo (Feature Tokenizer - Notebook 03) | `module_d_token` | `[64, 128, 192, 256]` | menor é mais simples (`simpler_is_lower = True`) |

## 6. Métricas

- **Métrica primária:** AUC OvO (`auc_ovo`).
- **Métrica secundária:** G-Mean (`g_mean`), escolhida para avaliar o equilíbrio de sensibilidade entre classes em bases desbalanceadas e multiclasse (acompanhada de Acurácia e Entropia Cruzada nas tabelas gerais).

## 7. Regras de subamostragem ou de contexto (se houver)

- **Ausência de limite de contexto ou subamostragem interna no estimador:** Diferentemente de modelos baseados em aprendizado em contexto (*In-Context Learning*, como TabPFN, TabICL e TabDPT), o FT-Transformer (`pytabkit.FTT_D_Classifier`) é uma rede neural paramétrica treinada por gradiente estocástico (`AdamW`) em *mini-batches*. Por isso, o estimador não impõe janela máxima de contexto sobre o número de exemplos e não realiza subamostragem extra dentro de `build_group_model`.
- **Subamostragem padrão do protocolo experimental:** Aplica-se exclusivamente a regra padrão da infraestrutura da disciplina (`src/pipeline/cv_grid.py`, `src/pipeline/tune.py` e `src/pipeline/run_validation.py`):
  1. **Na busca de hiperparâmetros (`tune`) e na CV interna de desenvolvimento (`run_validation` e `cv_grid`):** quando o conjunto de treino de um fold externo excede `tune_max_samples = 10_000` instâncias (caso do regime grande, como `bank-marketing` com $n = 45.211$), utiliza-se uma subamostra estratificada de `10.000` instâncias (`stratified_subsample`, `seed = 42`) antes de gerar os 3 folds internos.
  2. **Na medição de desempenho no treino interno (`validation_train.csv`):** o estimador já ajustado no fold interno é avaliado sobre uma subamostra estratificada de até `train_eval_max = 2_000` instâncias do próprio treino interno (`seed = 42`), conforme implementado em `run_validation.py`.
  3. **No ajuste final de teste (`final_test`):** após a seleção dos hiperparâmetros, o estimador final de cada sistema é ajustado (`fit`) sobre a totalidade ($100\%$) dos índices de treino do fold externo oficial, sem truncamento de amostras.