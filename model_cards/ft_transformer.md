# Model Card: FT-Transformer (Feature Tokenizer + Transformer)

> Grupo 6 (Gabriel Stamford, Matheus, Celso, Pedro), IF699 Aprendizagem de Máquina, graduação, 2026.2. Estrutura inspirada em Mitchell et al. (2019), com as extensões da disciplina (template em `model_cards/TEMPLATE.md`). Os números de desempenho final vêm de `results/test.csv` (avaliação final única) e de `notebooks/04_analise_descritiva.ipynb`; os de desenvolvimento e de overfitting vêm de `results/validation.csv`, `results/validation_train.csv`, `notebooks/03_demo_modelo_grupo.ipynb` e `notebooks/05_overfitting.ipynb` (detalhes e tabelas em `entregaveis/fontes/relatorio-template/relatorio.tex`). Onde um dado não foi medido, isso é dito explicitamente.

## 1. Detalhes do modelo

- **Nome e versão:** FT-Transformer (*Feature Tokenizer + Transformer*), usado por meio de `pytabkit.FTT_D_Classifier`, pacote `pytabkit` 1.7.3 (`uv.lock`).
- **Autores e artigo original:** Yury Gorishniy, Ivan Rubachev, Valentin Khrulkov, Artem Babenko. *Revisiting Deep Learning Models for Tabular Data*. NeurIPS 2021 (vol. 34, pp. 18932-18943).
- **Repositório oficial:** código do artigo em `https://github.com/yandex-research/rtdl-revisiting-models` (o relatório cita o nome antigo `tabular-dl-revisiting-models`); implementação usada no projeto: `https://github.com/dholzmueller/pytabkit`.
- **Licença do código:** `pytabkit`: Apache-2.0 (lido nos metadados do pacote instalado). Repositório do artigo: Apache-2.0 segundo uma busca na web, **não confirmada diretamente no GitHub** (conferir antes de citar como definitiva).
- **Licença dos pesos pré-treinados:** N/A, o modelo não é pré-treinado (seção 6).
- **Família arquitetural:** rede neural paramétrica com *Feature Tokenizer* (um embedding por atributo, numérico ou categórico) seguido de blocos Transformer PreNorm com autoatenção multi-cabeça (8 cabeças), FFN com ReGLU e token `[CLS]` para a classificação; treino ponta a ponta por gradiente (AdamW).
- **Contagem de parâmetros:** todos treináveis (não há parâmetros fixos nem pré-treinados). Medida por contagem direta de `torch.nn.Module.parameters()` do `FT_Transformer` com dados sintéticos de 2 classes: configuração padrão (`L=3, d=192`) com p = 13 atributos mistos (`bank-marketing`): 903.170; com p = 20 atributos numéricos: 899.714; com p = 86 numéricos: 925.058; com p = 86 categóricos binários (`NATICUSdroid`): 958.082; configuração `L = 1, d = 152` com p = 20: 192.838; maior configuração observada em `validation.csv` para `NATICUSdroid` (fold 2: `L = 2, d = 496, r_ffn = 2,131`): 5.296.050 (teto do `search_space` com `L = 4, d = 512, r_ffn = 8/3` e p = 86: 12.787.882). Os valores acima **não** foram extraídos dos checkpoints do `final_test`.
- **Complexidade computacional:** com n instâncias, k atributos (tokens), d = `module_d_token`, L = `module_n_layers`: treino O(E · n · L · (k² · d + k · d²)) para E épocas; inferência O(L · (k² · d + k · d²)) por instância; memória de atenção O(n_heads · k²) por instância. O custo quadrático em k motivou a exclusão a priori de `Bioresponse` (k = 1.776, onde apenas uma matriz de atenção em lote B = 256 exigiria 24,09 GiB em float32) e `hiva_agnostic` (k = 1.617).
- **Pico de memória observado e solução alternativa por inferência:** os experimentos originais (`run_validation` e `final_test`) utilizaram inicialmente a GPU NVIDIA Tesla T4 do Google Colab (15.360 MiB de VRAM, 12 GiB de RAM), porém a sessão desconectou antes da coleta de `torch.cuda.max_memory_allocated()` / `nvidia-smi` e `final_test` é irrepetível sob o `protocolo.lock`. Como solução alternativa explícita (seguindo a orientação de basear a aferição em inferência), executou-se em CPU local Windows 11 o perfilamento da passagem de inferência sobre entradas sintéticas com as mesmas dimensões da seleção: (i) rastreamento dos tensores PyTorch em `float32` (`B = 256`, `torch.no_grad()`, `TorchDispatchMode`), obtendo pico de tensores vivos (pesos + ativações) de **25,06 MiB** (`bank-marketing`, p = 13 misto), **36,14 MiB** (p = 20 num.), **205,20 MiB** (0,20 GiB em `group_default` para `NATICUSdroid`, p = 86), **429,14 MiB** (0,42 GiB na maior configuração observada em validação para `NATICUSdroid`: `L=2, d=496`) e teto de **589,67 MiB** (0,58 GiB em `L=4, d=512, r_ffn=8/3`); e (ii) medição ponta a ponta de RAM residente (`WorkingSetSize`) durante `predict_proba`, com incremento de +12,9 MiB (2.497 × 86) e +10,1 MiB (15.070 × 13) e pico global do processo de **752,9 MiB** (0,74 GiB). Somando ativações retidas, gradientes e estados AdamW no treino (ordem de 1 a 2,5 GiB), todas as 180 execuções concluíram com `status = ok` e zero *out-of-memory* na T4 de 15.360 MiB e 12 GiB de RAM.
- **Extra e dependências:** extra `baselines` do `pyproject.toml`: `torch>=2.10,<2.14` (instalado: 2.13.0) e `pytabkit[models]>=1.7.3,<1.8` (instalado: 1.7.3); `optuna` 4.9.0, `scikit-learn` 1.9.1. GPU no Colab: driver NVIDIA 580.82.07 (a versão do CUDA não foi registrada).
- **Ponto de entrada no repositório:** `src/models/group_model.py::build_group_model(seed, **params)`, que devolve `ImputedClassifier(FTT_D_Classifier(random_state=seed, **params))` (`src/models/wrappers.py`).
- **Configuração padrão (`group_default`):** Gorishniy et al. (2021), Tabela 12 (Apêndice E.2), já embutida em `FTT_D_Classifier`: `module_n_layers = 3`, `module_d_token = 192`, `module_n_heads = 8`, ReGLU com `module_d_ffn_factor = 4/3`, `module_attention_dropout = 0,2`, `module_ffn_dropout = 0,1`, `module_residual_dropout = 0,0`, PreNorm e vieses por atributo ativos, inicialização Kaiming, AdamW com `lr = 1e-4` e `optimizer_weight_decay = 1e-5`. Parâmetros fixos nas duas variantes (`DefaultParams.FTT_D_CLASS` do `pytabkit`): `batch_size = 256`, `max_epochs = 300`, parada antecipada com paciência de 16 épocas em 20% do treino, sem escalonador de `lr`, quantis no pré-processamento numérico.
- **Espaço de busca (`group_tuned`):** Gorishniy et al. (2021), Tabela 13 (Conjunto A), declarado a priori em `docs/declaracoes_a_priori.md` (commit `fd5867b`), sem uso dos resultados por dataset do leaderboard do TabArena:

  | Hiperparâmetro | Tipo | Faixa | Escala | Origem / adaptação |
  |---|---|---|---|---|
  | `module_n_layers` | inteiro | [1, 4] | linear | Tabela 13 (A) |
  | `module_d_token` | inteiro, passo 8 | [64, 512] | linear | Tabela 13 (A); passo 8 para divisibilidade por `module_n_heads = 8` |
  | `module_d_ffn_factor` | real | [2/3, 8/3] | linear | Tabela 13 (A) |
  | `module_attention_dropout` | real | [0,0, 0,5] | linear | Tabela 13 (A) |
  | `module_ffn_dropout` | real | [0,0, 0,5] | linear | Tabela 13 (A) |
  | `module_residual_dropout` | real | [0,0, 0,2] | linear | adaptado: `{0, U[0; 0,2]}` do artigo vira `U[0,0; 0,2]` contínua |
  | `lr` | real | [1e-5, 1e-3] | log | Tabela 13 (A) |
  | `optimizer_weight_decay` | real | [1e-6, 1e-3] | log | Tabela 13 (A) |

  Orçamento: Optuna (TPE, semente 42), 20 tentativas, CV interna de 3 folds, limite de 600 s por fold externo (verificado entre tentativas), subamostra estratificada de até 10.000 instâncias, métrica da busca: AUC OvO.

## 2. Uso pretendido

- **Caso de uso primário:** classificação supervisionada em dados tabulares.
- **Casos de uso fora de escopo:** dados não IID, séries temporais, imagens e texto bruto (o modelo só foi avaliado em tabelas IID); dimensionalidade muito alta (k na casa de milhares), por causa do custo quadrático da atenção, **não testada empiricamente** neste projeto.
- **Usuários pretendidos:** pesquisadores e profissionais que precisem de um modelo neural treinável ponta a ponta para dados tabulares, ou de uma comparação com GBDTs.
- **Faixa de n suportada:** avaliado de n = 1.000 (`credit-g`) a n = 45.211 (`bank-marketing`). O relatório indica que acima de 10.000 a 50.000 instâncias a GPU é praticamente necessária.
- **Faixa de p e de classes suportada:** avaliado com 6 a 86 atributos (até 86 categóricos em `NATICUSdroid`) e 2 ou 3 classes. Categóricos entram por tabelas de embedding; valores ausentes numéricos exigem o `ImputedClassifier`.
- **Condições operacionais:** GPU recomendada (todos os resultados foram obtidos em Tesla T4 no Colab). Tempo total mediano por fold externo (36 folds): `group_default` 13,28 s; `group_tuned` 642,39 s (dos quais a busca é 613,36 s).

## 3. Fatores observados

Dimensões em que o desempenho varia, avaliadas nos 12 datasets selecionados pelo grupo (análise descritiva, sem teste de hipótese):

- **Tamanho do dataset:** 4 pequenos (n < 2.500), 4 médios (2.500 ≤ n < 10.000) e 4 grandes (n ≥ 10.000). Principal fator: o modelo é melhor no regime médio e pior no pequeno.
- **Número de classes:** 10 binários e 2 multiclasse (ambos com 3 classes, nenhum no regime grande: `SDSS17`, n = 78.053, foi excluído a priori por tamanho).
- **Proporção de atributos categóricos:** 6 datasets com baixa proporção (< 25%) e 6 com alta (≥ 25%).
- **Valores ausentes:** 4 datasets com ausentes e 8 sem. Tratamento: `ImputedClassifier` (mediana do treino mais indicador `<coluna>__ausente`), também nos três GBDTs.
- **Outros fatores relevantes:** desbalanceamento (`churn`, classe positiva com 14,1%) e amostra muito pequena com `batch_size = 256` (`hazelnut-spread`, cerca de 4 lotes por época).

## 4. Métricas alcançadas (avaliação final, `results/test.csv`)

Uma medida por dataset (média dos testes dos 3 folds externos); depois, média e desvio entre os N = 12 datasets completos (nenhum excluído). O posto médio é calculado entre os 4 sistemas da comparação principal (`group_tuned`, LightGBM, XGBoost e CatBoost). `group_default` não entra no posto porque é a mesma arquitetura do grupo sem busca: incluí-lo deslocaria os postos de 1..4 para 1..5 por causa da disputa interna entre as duas variantes; o efeito da busca é isolado na ablação (seção 7).

| Métrica | `group_default` | `group_tuned` | Posto médio (`group_tuned`) | V/E/D de `group_tuned` contra o melhor baseline |
|---|---|---|---|---|
| AUC OvO | 0,8193 ± 0,1190 | 0,8407 ± 0,0842 | 2,67 | 5/0/7 (CatBoost) |
| Acurácia (ACC) | 0,8042 ± 0,1333 | 0,8046 ± 0,1346 | 2,50 | 5/0/7 (CatBoost) |
| G-Mean | 0,6013 ± 0,2540 | 0,6117 ± 0,2545 | 2,25 | 5/0/7 (CatBoost) |
| Entropia cruzada (CE) | 0,4199 ± 0,1991 | 0,4204 ± 0,2058 | 2,42 | 5/0/7 (LightGBM) |
| Tempo total por fold (s, mediana de 36 folds) | 13,28 | 642,39 | N/A | N/A |

Melhor baseline: o de menor posto médio na métrica da linha (CatBoost em AUC OvO, ACC e G-Mean; LightGBM em CE). Para comparação, AUC OvO média: LightGBM 0,8607 ± 0,0896, CatBoost 0,8598 ± 0,0883, XGBoost 0,8421 ± 0,1038. A seção 7 traz as contagens contra cada baseline.

Decomposição do custo de `group_tuned` (mediana por fold, 36 folds): busca 613,36 s, treino 18,80 s, predição 0,17 s. O tempo de busca é o efetivo (`tune_time_s`) e excede o limite de 600 s em 21 dos 36 folds porque o limite é verificado entre tentativas; máximo observado: 717,2 s. Média do tempo total por fold: 519,31 s (busca 482,52 s).

**Validação interna vs. teste (AUC OvO, média entre datasets):** `group_default` 0,8122 (validação) vs. 0,8193 (teste); `group_tuned` 0,8351 (validação, otimista) vs. 0,8407 (teste). Em média **não houve queda** no teste, o que é esperado aqui porque a validação interna treina com 4/9 da base (2/3 do treino externo) e a avaliação final treina com 2/3, sem o corte de 10.000 instâncias. O otimismo de `group_tuned` aparece por dataset: o teste ficou abaixo da validação interna em `credit-g` (0,7781 → 0,7468), `maternal_health_risk` (0,8668 → 0,8610), `HR_Analytics` (0,7991 → 0,7961) e `jm1` (0,7256 → 0,7245).

### Resultados por regime (AUC OvO no teste, `group_tuned`, média entre datasets; n de datasets entre parênteses)

- **Tamanho:** pequeno: 0,8215 (4); médio: 0,9320 (4); grande: 0,7685 (4). No regime médio `group_tuned` tem o melhor posto médio (1,75) e a maior média, à frente de LightGBM (0,9292), CatBoost (0,9271) e XGBoost (0,9234). No grande os quatro sistemas diferem em no máximo 0,0041 de AUC OvO. No pequeno `group_tuned` fica em último (posto médio 3,25) contra 0,8810 (LightGBM), 0,8798 (CatBoost) e 0,8347 (XGBoost).
- **Número de classes:** binário: 0,8355 (10); multiclasse: 0,8665 (2).
- **Proporção categórica:** baixa: 0,8418 (6); alta: 0,8396 (6) (na alta, ao lado do LightGBM com 0,8407).
- **Valores ausentes:** com: 0,8397 (4); sem: 0,8412 (8).

## 5. Dados de avaliação e protocolo

- **Origem:** 12 datasets de classificação do TabArena-v0.1 (suíte OpenML 457), escolhidos pelo grupo a partir do catálogo, antes de qualquer resultado (`data/selecao_datasets.txt`, `docs/declaracoes_a_priori.md`).
- **Distribuição por regime:** 4 pequenos + 4 médios + 4 grandes; pequenos: 3 binários e 1 multiclasse; médios: 3 binários e 1 multiclasse; grandes: 4 binários.
- **Critérios da seleção:** estratificação por tamanho e diversidade de domínio; cobertura de ausentes e de proporção categórica em todos os regimes; exclusão a priori de `Bioresponse` e `hiva_agnostic` (k > 1.600, custo quadrático da atenção) e de `SDSS17` (n = 78.053, único multiclasse grande). Aviso esperado de `check_selection`: regime `large` sem problema multiclasse.
- **Divisão dos dados (CV aninhada):** CV externa com as partições oficiais das tasks do OpenML (repetição 0, 3 folds estratificados); CV interna de 3 folds estratificados no treino de cada fold externo (subamostra de até 10.000), usada pela busca e por todos os estudos. Dois folds externos compartilham metade do treino, por isso a unidade de comparação é o dataset (N = 12) e não o fold.
- **Papel de `validation.csv`:** apenas diagnóstico (o treino de um fold externo contém o teste dos outros). 540 linhas, todas `ok`, 0 erro; o relatório não registra nenhuma correção de execução posterior e, entre os commits recentes, o único com prefixo `fix` (`7e43190`) alterou apenas o notebook 03 (resumo `n_train`/`n_val`).
- **Congelamento:** `results/protocolo.lock` comitado em `d7da0af6ba72f9b82d0c487c163b664e3acba0fa` (2026-11-14 18:11 -03), com o sha256 de 29 arquivos de `src/` e `data/`; commit congelado registrado no lock (`git_commit`): `97b6384eddbefe27ba9a16f46a02566ea3f16d09`; sha256 do lock: `f438907e905732488aaa5d2de96f5c9ff91fe7ce0dd210ace706b646a8bff37b`; recongelamentos antes do teste: nenhum (um único commit toca `results/protocolo.lock`).
- **Teste usado uma única vez:** `results/test_log.csv` registra 1 avaliação inicial (`2026-11-14T21:22:24+00:00`, `combinacoes=180; resume=False`), 180 eventos `sistema` com `ok` e 1 `fim` (`2026-11-15T02:52:04+00:00`, `180 de 180 combinações ok`): 0 retomadas, nenhuma justificativa necessária. Commit dos resultados: `707cba57ad`. `check_protocol`: **APROVADO** (7 itens `[OK]`, sem avisos).
- **Decisões declaradas a priori:** espaço de busca, subconjunto de datasets dos estudos (`363674`, `363623`, `363676`, fold externo 0) e grades, registrados em `docs/declaracoes_a_priori.md` (commit `fd5867b`).
- **Datasets excluídos da comparação descritiva:** nenhum (todos os sistemas concluíram os 3 folds externos nos 12 datasets).
- **Pré-processamento:** mediana do treino mais indicador de ausência (`ImputedClassifier`); codificação de categóricos por índices de embedding e transformação numérica por quantis dentro do `FTT_D_Classifier`; tudo ajustado só no treino, dentro de `fit`. Subamostragem estratificada de 10.000 instâncias apenas na busca e na CV interna; o ajuste final de `final_test` usa 100% do treino externo.
- **Lista dos datasets:**

  | Dataset | Task ID | n | Atributos (categóricos) | Classes | Regime |
  |---|---|---|---|---|---|
  | `maternal_health_risk` | 363685 | 1.014 | 6 (0) | 3 | pequeno |
  | `credit-g` | 363626 | 1.000 | 20 (13) | 2 | pequeno |
  | `Marketing_Campaign` | 363684 | 2.240 | 25 (8) | 2 | pequeno |
  | `hazelnut-spread-contaminant-detection` | 363674 | 2.400 | 30 (0) | 2 | pequeno |
  | `students_dropout_and_academic_success` | 363704 | 4.424 | 36 (17) | 3 | médio |
  | `churn` | 363623 | 5.000 | 19 (4) | 2 | médio |
  | `polish_companies_bankruptcy` | 363694 | 5.910 | 64 (0) | 2 | médio |
  | `NATICUSdroid` | 363689 | 7.491 | 86 (86) | 2 | médio |
  | `heloc` | 363676 | 10.459 | 23 (0) | 2 | grande |
  | `jm1` | 363712 | 10.885 | 21 (0) | 2 | grande |
  | `HR_Analytics_Job_Change_of_Data_Scientists` | 363679 | 19.158 | 12 (9) | 2 | grande |
  | `bank-marketing` | 363618 | 45.211 | 13 (7) | 2 | grande |

## 6. Dados de treino e pré-treino

- **O modelo é pré-treinado, treinado do zero ou híbrido?** Treinado do zero em cada fold, sem pré-treino (rede paramétrica treinada por gradiente com parada antecipada).
- **Dados de pré-treino (se aplicável):** N/A.
- **Risco de sobreposição com os datasets de avaliação:** não há pré-treino do FT-Transformer, logo não há esse risco para o modelo tema. Para os baselines, as configurações TD do `pytabkit` foram meta-aprendidas por Holzmüller et al. (2024) em um portfólio de bases tabulares; **não verificamos** se os 12 datasets selecionados participaram dessa meta-aprendizagem, então o risco de sobreposição não pode ser excluído (e, se houver, favorece os baselines). Os públicos clássicos do OpenML presentes na seleção (`credit-g`, `bank-marketing`) são os mais prováveis.
- **Vieses possivelmente herdados do pré-treino:** N/A (sem pré-treino). O modelo é sensível a desbalanceamento e a amostras muito pequenas (seção 8).

## 7. Análise quantitativa descritiva

Sobre `results/test.csv`, sem testes de hipótese. Métrica primária: AUC OvO, declarada antes da análise. N = 12, k = 4.

- **Postos por dataset (`mean_rank_per_dataset`, AUC OvO):** CatBoost 2,08 ± 0,90, LightGBM 2,25 ± 0,87, `group_tuned` 2,67 ± 1,50, XGBoost 3,00 ± 1,04. Número de datasets em que cada sistema é o melhor: `group_tuned` 5, CatBoost 3, LightGBM 3, XGBoost 1. A ordem difere da ordem das médias (LightGBM > CatBoost > XGBoost > `group_tuned`) porque os postos ignoram a escala: `hazelnut-spread` (GBDTs ≈ 0,97 contra 0,7928 de `group_tuned`) e `Marketing_Campaign` (XGBoost 0,6765) puxam as médias.
- **Vitórias, empates e derrotas de `group_tuned` (`wins_ties_losses`, AUC OvO):** tolerância 0 (principal): contra LightGBM 5/0/7, XGBoost 6/0/6, CatBoost 5/0/7; diferença média ± desvio: −0,0200 ± 0,0534, −0,0015 ± 0,0862, −0,0191 ± 0,0546. Sensibilidade com tolerância 0,005 (empate técnico): 2/7/3, 5/3/4 e 2/5/5.
- **Padrão vs. com busca (`ablation_table`):** em AUC OvO a busca melhora, empata e piora em 5/0/7 datasets; diferença média = +0,0213 (0,8193 → 0,8407); tempo médio de busca = 482,5 s por fold. O ganho médio vem quase todo de `hazelnut-spread` (+0,2527): sem ele a diferença média cai para +0,0003 e a mediana das diferenças é −0,0001. Em 5 das 7 pioras a variação é residual (−0,0001 a −0,0014); as maiores são `credit-g` (−0,0126) e `HR_Analytics` (−0,0050). O ganho só compensa claramente quando a configuração padrão colapsa por parada antecipada em amostra pequena.
- **Magnitude vs. variabilidade:** em 7 dos 12 datasets a diferença absoluta de `group_tuned` para o LightGBM é ≤ 0,005, da ordem do desvio entre os 3 folds externos de cada dataset (de 0,0003 a 0,0660 na tabela por dataset). As diferenças grandes concentram-se em `hazelnut-spread` (−0,17 a −0,18 contra os GBDTs), `maternal_health_risk` (−0,06 a −0,08) e `Marketing_Campaign` (+0,2090 sobre o XGBoost).
- **Métrica secundária (G-Mean e CE):** os resultados **não são estáveis** entre métricas, e a troca favorece `group_tuned`. G-Mean: posto médio 2,25 (2º, atrás do CatBoost com 1,67), placares 8/0/4 contra LightGBM, 8/0/4 contra XGBoost e 5/0/7 contra CatBoost; ablação 8/1/3 (+0,0104). CE (menor é melhor): posto médio 2,42 (2º, atrás do LightGBM com 1,92), placares 5/0/7 contra LightGBM, 7/0/5 contra XGBoost e 7/0/5 contra CatBoost; ablação 6/0/6 (−0,0005).
- **Regimes e custo:** `group_tuned` se destaca no regime médio (posto médio 1,75) e é competitivo com alta proporção categórica e com ausentes; perde no regime pequeno (posto 3,25) e fica empatado tecnicamente no grande. Custo: mediana de tempo total por fold entre datasets de 631,46 s (`group_tuned`), 13,36 s (`group_default`), 1,38 s (LightGBM), 1,86 s (XGBoost) e 4,06 s (CatBoost); LightGBM e CatBoost dominam a fronteira de Pareto custo vs. desempenho, e o custo mediano de `group_tuned` é cerca de 456 vezes o do LightGBM.
- **Sensibilidade e estudo específico (CV interna, fold externo 0 de `363674`, `363623` e `363676`):** `module_attention_dropout` ∈ {0,0 a 0,5}: efeito claro só em `churn` (pico 0,4, AUC OvO de validação 0,9013); `lr` ∈ {1e-5 a 1e-3}: forte sensibilidade em `hazelnut-spread` (AUC OvO de validação abaixo de 0,5 com 3e-4 e 1e-3) e robustez em `churn` e `heloc`; estudo específico `module_d_token` ∈ {64, 128, 192, 256}: d = 64 eleva `hazelnut-spread` de 0,5561 para 0,7218 e reduz `churn` (0,8885 contra 0,9032 com d = 256).
- **Limites das conclusões:** pode-se descrever, para estes 12 datasets e este protocolo, a posição do modelo (posto médio 2,67 em AUC OvO, 5 primeiros lugares, 2º em G-Mean e CE) e os casos em que a diferença supera o desvio entre folds. Não se pode afirmar superioridade ou inferioridade geral frente aos GBDTs, nem que diferenças pequenas de média ou de posto se repitam em outras bases (N = 12, sem teste de hipótese), nem extrair regras causais dos regimes (2 a 6 datasets por estrato, um único dataset atípico muda a média), nem atribuir as diferenças só à arquitetura sem descontar a assimetria de busca.

## 8. Overfitting e viés-variância

Fase de desenvolvimento (CV interna no treino dos folds externos; o teste não é usado).

- **Lacuna de generalização (`generalization_gap`, AUC OvO, treino menos validação, 108 pares por sistema):** `group_default` 0,0346 ± 0,0369; `group_tuned` 0,0256 ± 0,0310 (validação otimista); LightGBM 0,0869 ± 0,0523; XGBoost 0,1256 ± 0,0876; CatBoost 0,0831 ± 0,0623. Por regime de tamanho (pequeno → médio → grande): `group_default` 0,0462 → 0,0354 → 0,0222; `group_tuned` 0,0354 → 0,0273 → 0,0142; a lacuna é maior nos datasets pequenos. Nenhum GBDT tem lacuna abaixo de 0,0831.
- **Métrica de treino:** medida numa subamostra de até 2.000 instâncias do treino interno. O FT-Transformer é paramétrico e não consulta instâncias de treino na predição (ao contrário de modelos de contexto ou de vizinhança), então a lacuna reflete o grau de memorização dos pesos, embora a métrica de treino continue otimista por construção.
- **Curva de complexidade do modelo tema:** hiperparâmetro `module_n_layers`, grade {1, 2, 3, 4, 5, 6}, menor é mais simples, um dataset por regime (`363674`, `363623`, `363676`, fold externo 0). Melhor média = 6 camadas em `hazelnut-spread` e 2 em `churn` e `heloc`; regra de 1 EP = 5 em `hazelnut-spread` e 1 em `churn` e `heloc`. O valor 5 de `hazelnut-spread` está **fora** do espaço de busca declarado ([1, 4]) e os valores 1 de `churn` e `heloc` estão dentro; a observação é diagnóstica e não alterou o espaço de busca nem o lock.
- **Curva de `num_leaves` do LightGBM:** grade {2, 4, 8, 16, 32, 64, 128}; melhor média = 16 (`hazelnut-spread`), 16 (`churn`) e 4 (`heloc`); regra de 1 EP = 4, 4 e 2, respectivamente.
- **Erros por classe (validação interna do fold externo 0, `results/preds_val/`):** em `churn` (classe `Yes` com 14,1%), recall(`Yes`) de `group_tuned` 0,7643, `group_default` 0,7176, CatBoost 0,6667, LightGBM 0,5414 e XGBoost 0,4841, com recall(`No`) acima de 0,974 em todos; G-Mean de `group_tuned` 0,8657 contra 0,6898 do XGBoost. Em `hazelnut-spread` (balanceado), o FT-Transformer com parada antecipada prevê uma única classe em cada fold interno, então recall zero numa classe e G-Mean de validação 0,0000 apesar de AUC OvO de 0,7338 em `group_tuned`. Em `heloc`, `group_tuned` equilibra as classes (recall 0,7255 e 0,7141), enquanto os GBDTs erram mais a classe `Good`.
- **Leitura viés-variância:** a configuração padrão tem pouca variância mas, em amostra muito pequena, subajusta por parada antecipada (`hazelnut-spread`); com n médio ou grande a lacuna cai e a rede passa a competir com as árvores. Os GBDTs memorizam mais (lacunas de 0,08 a 0,13). Os estudos são diagnósticos e não alteraram o espaço de busca nem o lock.

## 9. Considerações éticas

- **Riscos de uso indevido:** modelo opaco, sem interpretabilidade nativa forte (o artigo propõe estimar importância de atributos pela atenção do `[CLS]`, o que não foi avaliado aqui); não usar em decisões sensíveis (crédito, saúde, contratação) sem auditoria. A seleção contém bases desse tipo (`credit-g`, `heloc`, `maternal_health_risk`, `HR_Analytics`), usadas apenas como benchmark.
- **Desempenho por classe:** o modelo pode errar muito uma classe quando a amostra é pequena (`hazelnut-spread`: recall zero numa classe em cada fold interno na validação) e tende a atenuar o problema da classe rara em bases maiores (`churn`: recall(`Yes`) 0,7643). O G-Mean é a métrica que revela esse problema; a AUC OvO sozinha o esconde.
- **Dependência de licença de pesos:** N/A (sem pesos pré-treinados); dependências de código sob Apache-2.0, MIT e BSD (seção 1).
- **Impacto ambiental:** tempo de computação **registrado** em `results/`: desenvolvimento ≈ 362,9 min e avaliação final ≈ 328,5 min (19.712,74 s), cerca de 11,5 h de GPU Tesla T4 no Colab, dos quais a busca do Optuna é a maior parte (17.385,6 s no desenvolvimento e 17.370,69 s na avaliação final). Energia e emissões não foram medidas; os notebooks 02, 03 e 05 não entram nessa soma.
- **Recomendações de auditoria:** comparar com um modelo interpretável (EBM, APLR) e checar o recall por classe antes de qualquer uso em produção.

## 10. Avisos e recomendações

- **Quando usar este modelo:** bases de porte médio (2.500 ≤ n < 10.000), com atributos categóricos ou valores ausentes (imputados pelo `ImputedClassifier`), quando G-Mean ou entropia cruzada importam além da AUC OvO, há GPU e o orçamento de busca é aceitável (cerca de 10 minutos por fold em GPU T4).
- **Quando não usar este modelo:** amostras pequenas (n < 2.500; AUC OvO 0,8215 contra ≈ 0,88 de LightGBM e CatBoost e colapso em `hazelnut-spread`), tempo ou orçamento limitado (LightGBM roda em ≈ 1,4 s por fold) e atributos em quantidade muito alta (custo quadrático em k, não testado).
- **Alternativas recomendadas:** LightGBM (melhor relação custo vs. desempenho: maior AUC OvO média e menor tempo) e CatBoost (menor posto médio em AUC OvO, ACC e G-Mean); para interpretabilidade, EBM ou APLR.
- **Ameaças à validade:** assimetria de busca (só o modelo do grupo é ajustado por dataset; os baselines usam configurações TD fixas); imputação uniforme que difere do tratamento nativo de ausentes dos GBDTs (4 bases); subamostragem de 10.000 na busca contra o treino completo no ajuste final (regime grande); sem falhas de execução; poucos datasets por célula de regime (2 a 6); possível sobreposição das configurações TD com datasets do TabArena (não verificada); otimismo da validação interna de `group_tuned`; estudos de sensibilidade e curvas em um único fold externo e em 3 datasets.

## 11. Reprodutibilidade

- **Ambiente:** Python 3.12, `uv.lock` do repositório; extras: `baselines`.
- **Hardware:** `run_validation`, o estudo demonstrativo do notebook 03 e `final_test` em Google Colab: GPU NVIDIA Tesla T4 (15.360 MiB, driver 580.82.07), CPU Intel Xeon @ 2,00 GHz, 12 GiB de RAM, Python 3.12.3, scikit-learn 1.9.1. Análises pós-teste (notebooks 06 e 04), `check_protocol` e testes: PC local com Windows 11 (10.0.26300), Intel64 Family 6 Model 140, 8 CPUs lógicas.
- **Tempo total de execução:** desenvolvimento ≈ 362,9 min de tempo registrado; avaliação final 19.712,74 s de processamento (5 h 29 min 40 s de relógio, de 2026-11-14T21:22:24+00:00 a 2026-11-15T02:52:04+00:00).
- **Comandos:**
  ```bash
  uv sync --frozen --extra baselines
  uv run python -m src.pipeline.check_selection
  uv run python -m src.pipeline.run_validation
  git add -A && git commit -m "Código final do desenvolvimento"
  uv run python -m src.pipeline.freeze
  git add results/protocolo.lock && git commit -m "Congela o protocolo"
  uv run python -m src.pipeline.final_test
  git add results && git commit -m "Avaliação final"
  uv run python -m src.pipeline.check_protocol
  AM_STRICT=1 uv run pytest
  ```
- **Hash do commit congelado:** `97b6384eddbefe27ba9a16f46a02566ea3f16d09` (`git_commit` de `results/protocolo.lock`); lock comitado em `d7da0af6ba72f9b82d0c487c163b664e3acba0fa`; resultados em `707cba57ad`.
- **Arquivos do protocolo:** `results/protocolo.lock` (comitado antes dos resultados), `results/test_log.csv` e `results/test_manifest.json` versionados: sim; saída de `check_protocol`: APROVADO.
- **Situação dos testes:** todos os testes de aceitação e infraestrutura aprovados em modo estrito (`AM_STRICT=1 uv run pytest`: `86 passed` em `163.01s`) e zero apontamentos de lint (`uv run ruff check src data tests`: `All checks passed!`) na execução local após a última alteração de código. O CI no GitHub (`.github/workflows/testes.yml`) ainda precisa ser confirmado após o push final destas alterações de documentação/entregáveis.

## 12. Referências

- Gorishniy, Y., Rubachev, I., Khrulkov, V., Babenko, A. (2021). Revisiting Deep Learning Models for Tabular Data. NeurIPS, 34, 18932-18943.
- Mitchell, M. et al. (2019). Model Cards for Model Reporting. FAT*.
- Cawley, G. C., Talbot, N. L. C. (2010). On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. JMLR, 11, 2079-2107.
- Varma, S., Simon, R. (2006). Bias in Error Estimation When Using Cross-Validation for Model Selection. BMC Bioinformatics, 7, 91.
- Hastie, T., Tibshirani, R., Friedman, J. (2009). The Elements of Statistical Learning, 2. ed. Springer.
- Breiman, L., Friedman, J. H., Olshen, R. A., Stone, C. J. (1984). Classification and Regression Trees. Wadsworth.
- Holzmüller, D., Grinsztajn, L., Steinwart, I. (2024). Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data. NeurIPS.
- Erickson, N. et al. (2025). TabArena: A Living Benchmark for Machine Learning on Tabular Data. NeurIPS. https://tabarena.ai
