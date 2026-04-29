"""
calendar_features.py
====================
Features baseadas no calendário e em feriados.

Essas features capturam sazonalidade cíclica:
- Padrões semanais (mais vendas no fim de semana?)
- Padrões mensais (mês de dezembro tem pico de vendas?)
- Feriados (dias com comportamento atípico)

São fundamentais para modelos de séries temporais porque
o XGBoost não tem memória de sequência — ele depende de
features explícitas para capturar padrões temporais.
"""

import pandas as pd
import holidays
import logging

logger = logging.getLogger(__name__)


def add_calendar_features(df: pd.DataFrame, country: str = "US") -> pd.DataFrame:
    """
    Adiciona features derivadas da coluna 'date'.

    Features criadas:
    - day_of_week: 0=Segunda, 6=Domingo
    - month: 1 a 12
    - week_of_year: 1 a 52/53
    - year: 2013, 2014, ...
    - day_of_month: 1 a 31
    - quarter: 1 a 4
    - is_weekend: 1 se sábado ou domingo, 0 caso contrário
    - is_month_start: 1 se primeiro dia do mês
    - is_month_end: 1 se último dia do mês
    - is_holiday: 1 se é feriado no país especificado

    Args:
        df: DataFrame com coluna 'date' em formato datetime
        country: código do país para feriados (padrão: "US")

    Returns:
        DataFrame com novas features adicionadas
    """
    df = df.copy()

    # Extraindo componentes da data diretamente do dtype datetime
    df["day_of_week"] = df["date"].dt.dayofweek          # 0=Seg, 6=Dom
    df["month"] = df["date"].dt.month                    # 1-12
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)  # 1-52
    df["year"] = df["date"].dt.year
    df["day_of_month"] = df["date"].dt.day               # 1-31
    df["quarter"] = df["date"].dt.quarter                # 1-4

    # Feature binária: fim de semana (alta vendas no varejo)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Início/fim de mês: padrões de compra mensais
    df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
    df["is_month_end"] = df["date"].dt.is_month_end.astype(int)

    # ─── Feriados ───────────────────────────────────────────
    # Usamos a biblioteca 'holidays' para identificar feriados americanos.
    # Em feriados, o comportamento de compras muda drasticamente
    # (Black Friday, Natal, etc.)
    #
    # Estratégia: pré-computamos o set de anos presentes no dataset
    # para evitar recriar o objeto de feriados desnecessariamente.
    years = df["date"].dt.year.unique().tolist()

    try:
        country_holidays = holidays.country_holidays(country, years=years)
        df["is_holiday"] = df["date"].dt.date.map(
            lambda d: 1 if d in country_holidays else 0
        )
        n_holidays = df["is_holiday"].sum()
        logger.info(f"✅ Features de feriados adicionadas: {n_holidays} dias marcados como feriado ({country})")
    except Exception as e:
        logger.warning(f"⚠️  Não foi possível carregar feriados: {e}. Usando zeros.")
        df["is_holiday"] = 0

    calendar_features = [
        "day_of_week", "month", "week_of_year", "year", "day_of_month",
        "quarter", "is_weekend", "is_month_start", "is_month_end", "is_holiday"
    ]
    logger.info(f"Features de calendário criadas: {calendar_features}")

    return df
