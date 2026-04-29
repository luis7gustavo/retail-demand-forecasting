"""
lag_features.py
===============
Features de lag (valores passados da série temporal).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
O QUE SÃO LAG FEATURES?
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
lag_k = valor de 'sales' k dias atrás na mesma série.

Exemplo para a série (store=1, item=5):
  date       | sales | lag_7 | lag_14 | lag_30
  2017-01-08 |  42   |  38   |   35   |   40
  2017-01-09 |  45   |  41   |   37   |   38

Por quê são úteis?
- Captura autocorrelação da série (hoje depende do passado)
- lag_7 captura o padrão semanal (hoje vs. mesmo dia da semana passada)
- lag_14 e lag_30 capturam padrões de médio prazo

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DATA LEAKAGE: POR QUE NÃO USAR lag_0 (valor atual)?
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Data leakage ocorre quando o modelo usa informações do futuro
durante o treino, inflando artificialmente as métricas.

lag_k (k >= 1) usa APENAS dados passados → sem leakage ✅
lag_0 (valor atual) → seria o próprio target → leakage óbvio ❌

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
IMPORTANTE: groupby antes do shift
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
O shift DEVE ser feito dentro de cada grupo (store, item).
Se fizéssemos shift no DataFrame inteiro, o lag_7 do
primeiro dia de (store=1, item=6) usaria o último dia de
(store=1, item=5) → bug silencioso e grave!
"""

import pandas as pd
import logging

logger = logging.getLogger(__name__)


def add_lag_features(
    df: pd.DataFrame,
    lag_days: list = None
) -> pd.DataFrame:
    """
    Adiciona lag features para cada série (store, item).

    ANTI-LEAKAGE: shift(k) garante que lag_k usa vendas de k dias atrás.
    GROUPBY: o shift é aplicado dentro de cada série temporal individualmente.

    Args:
        df: DataFrame ordenado por (store, item, date) com coluna 'sales'
        lag_days: lista de lags em dias (padrão: [7, 14, 30])

    Returns:
        DataFrame com novas colunas lag_7, lag_14, lag_30
    """
    if lag_days is None:
        lag_days = [7, 14, 30]

    df = df.copy()

    # Agrupamos por série temporal (store + item)
    # e aplicamos shift dentro de cada grupo
    group = df.groupby(["store", "item"])["sales"]

    for lag in lag_days:
        col_name = f"lag_{lag}"
        # shift(lag) dentro do grupo: para cada ponto t,
        # lag_k[t] = sales[t-k] da mesma série
        df[col_name] = group.shift(lag)

        n_nulls = df[col_name].isnull().sum()
        logger.info(
            f"  {col_name}: criado. "
            f"NaNs nas primeiras {lag} observações de cada série: {n_nulls:,} "
            f"({n_nulls/len(df)*100:.1f}%)"
        )

    logger.info(
        f"✅ Lag features criadas: {[f'lag_{l}' for l in lag_days]}\n"
        f"   ⚠️  Linhas com NaN nos lags serão removidas antes do treino."
    )

    return df
