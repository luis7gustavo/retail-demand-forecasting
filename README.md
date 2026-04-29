# Retail Demand Forecasting

> Previsão de demanda diária para múltiplas lojas e produtos usando um modelo global XGBoost, features temporais e comparação contra baseline sazonal.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Status](https://img.shields.io/badge/Status-Demo%20Execut%C3%A1vel-yellow)
![Forecasting](https://img.shields.io/badge/Forecasting-Time%20Series-green)
![Model](https://img.shields.io/badge/Model-XGBoost-red)

---

## Visão Geral

Este projeto prevê vendas diárias para várias combinações de loja e produto. Em vez de treinar um modelo por série, ele usa um modelo global: um único XGBoost aprende padrões compartilhados entre lojas, produtos, calendário, lags e médias móveis.

Para remover o bloqueio de execução local, o repositório agora inclui um dataset sintético pequeno em `sample_data/train_sample.csv`. Ele preserva o mesmo schema do Kaggle e permite validar o pipeline completo em poucos segundos.

---

## Problema De Negócio

Redes de varejo precisam prever demanda para planejar estoque, compras, logística e reposição. O desafio é que cada combinação loja-produto forma uma série temporal própria.

O projeto testa se um modelo global consegue superar uma regra simples e forte:

```text
previsão de hoje = venda do mesmo dia da semana anterior
```

Essa comparação é essencial porque o varejo costuma ter sazonalidade semanal forte.

---

## Dataset

Dataset principal esperado:

- Fonte: Store Item Demand Forecasting Challenge, Kaggle.
- Arquivo esperado: `data/raw/train.csv`.
- Colunas: `date`, `store`, `item`, `sales`.

Dataset demo incluído:

- Arquivo: `sample_data/train_sample.csv`.
- Volume: 3.300 linhas.
- Escopo: 3 lojas, 5 produtos, 220 dias.
- Uso: validação rápida de pipeline e métricas.

---

## Metodologia

1. Carregar dados brutos.
2. Validar schema, datas, nulos, duplicatas e continuidade temporal.
3. Criar features de calendário.
4. Criar lags `lag_7`, `lag_14` e `lag_30`.
5. Criar médias móveis com `shift(1)` para evitar vazamento.
6. Separar treino e teste por data.
7. Treinar XGBoost global.
8. Comparar contra baseline sazonal `lag_7`.
9. Gerar gráficos, métricas e previsão futura.

---

## Baseline

O baseline sazonal `lag_7` já está implementado em `evaluate.py`.

Ele é uma referência adequada porque responde à pergunta mínima de negócio: o modelo realmente melhora em relação a repetir a venda da semana anterior?

---

## Resultados Da Execução Demo

Comando executado:

```bash
python pipeline.py --data-path sample_data\train_sample.csv --skip-shap --future-days 7
```

Resultados no dataset demo:

| Modelo | MAE | RMSE | MAPE | Observação |
|---|---:|---:|---:|---|
| Baseline sazonal `lag_7` | 2.0029 | 2.5278 | não usado na decisão | Regra sem treinamento |
| XGBoost Global | 1.7186 | 2.1313 | 5.69% | Melhor RMSE |

Ganho do XGBoost sobre o baseline:

```text
15.69% de redução no RMSE
```

Esses números são apenas uma validação demo, não o resultado final do Kaggle. O resultado de portfólio deve ser recalculado com `data/raw/train.csv`.

---

## Estrutura

```text
retail-demand-forecasting/
|-- sample_data/
|   `-- train_sample.csv
|-- calendar_features.py
|-- feature_engineering.py
|-- lag_features.py
|-- rolling_features.py
|-- load_data.py
|-- validation.py
|-- train_model.py
|-- evaluate.py
|-- pipeline.py
|-- generate_sample_data.py
|-- exploratory_analysis.ipynb
|-- requirements.txt
`-- README.md
```

---

## Como Rodar

Instalação:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Rodar a demo incluída:

```bash
python pipeline.py --data-path sample_data\train_sample.csv --skip-shap --future-days 7
```

Rodar com o dataset completo do Kaggle:

```bash
python pipeline.py --data-path data\raw\train.csv --skip-shap
```

---

## Saídas Geradas

Após uma execução, o pipeline gera:

- `data/processed/features.csv`
- `models/xgboost_global.json`
- `outputs/metrics.csv`
- `outputs/1_sales_overview.png`
- `outputs/2_forecast_store1_item1.png`
- `outputs/3_feature_importance.png`
- `outputs/future_predictions.csv`

Esses arquivos são gerados localmente e ignorados pelo Git para evitar versionar artefatos pesados.

---

## Limitações

- O resultado demo usa dados sintéticos, então não deve ser apresentado como performance real de varejo.
- O dataset completo do Kaggle ainda precisa ser adicionado para a versão final de portfólio.
- O sample tem 220 dias; o próprio validador recomenda pelo menos 365 dias para séries temporais mais robustas.

---

## Comparação Planejada

Esta tabela deixa claro para o avaliador qual será a próxima camada de benchmark depois da demo executável:

| Modelo | Status | Papel na comparação |
|---|---|---|
| Baseline sazonal `lag_7` | Implementado | Referência simples e forte |
| XGBoost Global | Implementado | Modelo principal atual |
| LightGBM | Planejado | Benchmark tabular mais rápido |
| CatBoost | Planejado | Comparação robusta para categorias |

---

## Próximos Passos

- Rodar o pipeline no dataset Kaggle completo.
- Atualizar esta seção de resultados com MAE, RMSE, MAPE e ganho sobre baseline real.
- Adicionar validação temporal cruzada.
- Testar LightGBM ou CatBoost como comparação.

---

## Autor

Luis Gustavo  
GitHub: https://github.com/luis7gustavo
