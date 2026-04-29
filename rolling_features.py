"""
rolling_features.py
===================
Features de janela móvel (rolling statistics).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
O QUE SÃO ROLLING FEATURES?
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Estatísticas calculadas em uma janela deslizante de k dias anteriores.

rolling_mean_7[t] = média de sales[t-7 ... t-1]

Por quê são úteis?
- Capturam a tendência de curto e médio prazo
- Suavizam o ruído diário
- Complementam os lags (que capturam um único ponto no passado)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
POR QUE USAMOS shift(1) ANTES DO ROLLING?
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Sem shift(1):
  rolling(7).mean()[t] = média de sales[t-6 ... t]
  → inclui o valor ATUAL (t)!
  → DATA LEAKAGE: o modelo veria o próprio target durante o treino ❌

Com shift(1):
  shift(1) move os dados 1 posição para frente.
  rolling(7).mean()[t] = média de sales[t-7 ... t-1]
  → usa apenas dados ANTERIORES ao ponto t ✅

Isso é CRÍTICO para evitar data leakage em rolling features!

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ANALOGIA PARA PORTFÓLIO:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Imagine que você está prevendo as vendas de hoje.
Você não sabe quantas unidades vendeu hoje ainda.
Mas você sabe a média dos últimos 7 dias → isso é informação válida.
shift(1) + rolling simula exatamente esse cenário real.
"""

import pandas as pd
import logging

logger = logging.getLogger(__name__)


def add_rolling_features(
    df: pd.DataFrame,
    windows: list = None,
    stats: list = None
) -> pd.DataFrame:
    """
    Adiciona features de janela móvel com proteção contra data leakage.

    Implementação anti-leakage:
        shift(1) → rolling(window) → mean/std/min/max

    O shift(1) é aplicado antes do rolling para excluir o valor atual
    da janela, garantindo que apenas dados passados sejam usados.

    Args:
        df: DataFrame ordenado por (store, item, date)
        windows: lista de tamanhos de janela em dias (padrão: [7, 30])
        stats: lista de estatísticas a calcular (padrão: ['mean'])

    Returns:
        DataFrame com novas colunas rolling_{stat}_{window}
    """
    if windows is None:
        windows = [7, 30]
    if stats is None:
        stats = ["mean"]

    df = df.copy()

    group = df.groupby(["store", "item"])["sales"]

    for window in windows:
        for stat in stats:
            col_name = f"rolling_{stat}_{window}"

            # ─── ANTI-LEAKAGE: shift(1) antes do rolling ────────────
            # shift(1) dentro do grupo desloca os valores 1 posição.
            # Assim, quando aplicamos rolling(window).mean(),
            # o ponto t usa apenas [t-window, ..., t-1].
            shifted = group.shift(1)

            if stat == "mean":
                df[col_name] = shifted.rolling(window=window, min_periods=1).mean()
            elif stat == "std":
                df[col_name] = shifted.rolling(window=window, min_periods=2).std()
            elif stat == "min":
                df[col_name] = shifted.rolling(window=window, min_periods=1).min()
            elif stat == "max":
                df[col_name] = shifted.rolling(window=window, min_periods=1).max()
            else:
                logger.warning(f"Estatística '{stat}' não suportada. Pulando.")
                continue

            n_nulls = df[col_name].isnull().sum()
            logger.info(
                f"  {col_name}: criado. NaNs: {n_nulls:,}"
            )

    created_cols = [f"rolling_{s}_{w}" for w in windows for s in stats]
    logger.info(
        f"✅ Rolling features criadas: {created_cols}\n"
        f"   🔒 Anti-leakage: shift(1) aplicado antes de cada rolling window"
    )

    return df
