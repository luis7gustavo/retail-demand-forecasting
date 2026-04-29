"""
train_model.py
==============
Módulo de treinamento do modelo XGBoost Global.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
GLOBAL FORECASTING MODEL — COMO FUNCIONA?
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Um modelo global recebe TODAS as séries no mesmo conjunto de treino.

Cada linha de treino representa um (store, item, date) específico.
O modelo recebe:
  - Quem é a série? → store_id, item_id
  - Quando é? → day_of_week, month, week_of_year, ...
  - Como estava o passado? → lag_7, lag_14, rolling_mean_7, ...
  - É um dia especial? → is_weekend, is_holiday

E aprende a prever: sales

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
POR QUE XGBOOST?
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- Estado da arte em problemas tabulares
- Lida bem com features heterogêneas (numéricas + categóricas)
- Eficiente computacionalmente
- Feature importance nativa
- Compatível com SHAP para explicabilidade

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SPLIT TEMPORAL — SEM SHUFFLE!
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Em séries temporais, o split DEVE respeitar a ordem do tempo.
Nunca use train_test_split com shuffle=True em séries temporais!

  ERRADO: dados misturados → modelo "vê o futuro" → métricas infladas
  CERTO:  treino = período inicial, teste = período final
"""

import os
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import logging
from typing import Tuple, List

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Features utilizadas pelo modelo
# Ordem importa para reprodutibilidade
# ──────────────────────────────────────────────
FEATURE_COLUMNS = [
    # Identificadores da série (quem é?)
    "store",
    "item",
    # Features de calendário (quando é?)
    "day_of_week",
    "month",
    "week_of_year",
    "year",
    "day_of_month",
    "quarter",
    "is_weekend",
    "is_month_start",
    "is_month_end",
    "is_holiday",
    # Lag features (como estava o passado?)
    "lag_7",
    "lag_14",
    "lag_30",
    # Rolling features (qual a tendência recente?)
    "rolling_mean_7",
    "rolling_mean_30",
]

TARGET_COLUMN = "sales"


def temporal_train_test_split(
    df: pd.DataFrame,
    test_months: int = 3
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Divide o dataset em treino e teste respeitando a ordem temporal.

    ANTI-LEAKAGE: o período de teste é sempre POSTERIOR ao treino.
    Nunca misturamos dados futuros no treino.

    Estratégia:
    - Treino: todos os dados até (data_max - test_months)
    - Teste: últimos test_months meses

    Args:
        df: DataFrame completo ordenado temporalmente
        test_months: número de meses reservados para teste

    Returns:
        (df_train, df_test)
    """
    cutoff_date = df["date"].max() - pd.DateOffset(months=test_months)

    df_train = df[df["date"] <= cutoff_date].copy()
    df_test = df[df["date"] > cutoff_date].copy()

    train_pct = len(df_train) / len(df) * 100

    logger.info(f"Split temporal:")
    logger.info(f"  Treino: {df_train['date'].min().date()} → {df_train['date'].max().date()} ({len(df_train):,} linhas, {train_pct:.1f}%)")
    logger.info(f"  Teste:  {df_test['date'].min().date()} → {df_test['date'].max().date()} ({len(df_test):,} linhas, {100-train_pct:.1f}%)")

    return df_train, df_test


def prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepara as features (X) e o target (y) para o treinamento.

    Etapas:
    1. Seleciona apenas as colunas de features definidas em FEATURE_COLUMNS
    2. Remove linhas com NaN (originados dos lags nas primeiras observações)
    3. Separa X e y

    Args:
        df: DataFrame com todas as features criadas

    Returns:
        (X, y): features e target sem NaN
    """
    # Verificar se todas as features existem no DataFrame
    missing_features = [f for f in FEATURE_COLUMNS if f not in df.columns]
    if missing_features:
        raise ValueError(
            f"Features ausentes no DataFrame: {missing_features}\n"
            "Execute o feature engineering antes do treinamento."
        )

    # Selecionar features + target
    cols_needed = FEATURE_COLUMNS + [TARGET_COLUMN]
    df_model = df[cols_needed].copy()

    # Remover NaN (das primeiras observações dos lags)
    n_before = len(df_model)
    df_model = df_model.dropna()
    n_dropped = n_before - len(df_model)

    if n_dropped > 0:
        logger.info(
            f"Removidos {n_dropped:,} linhas com NaN nos lags "
            f"({n_dropped/n_before*100:.1f}% do total)"
        )

    X = df_model[FEATURE_COLUMNS]
    y = df_model[TARGET_COLUMN]

    logger.info(f"X shape: {X.shape} | y shape: {y.shape}")
    return X, y


def build_model(params: dict = None) -> xgb.XGBRegressor:
    """
    Constrói o modelo XGBoost com hiperparâmetros configurados.

    Hiperparâmetros principais:
    - n_estimators: número de árvores (mais → melhor, mas mais lento)
    - learning_rate: taxa de aprendizado (menor → mais conservador, precisa mais árvores)
    - max_depth: profundidade máxima de cada árvore (controla overfitting)
    - subsample: fração de amostras por árvore (regularização)
    - colsample_bytree: fração de features por árvore (regularização)

    Args:
        params: dicionário de hiperparâmetros (usa defaults se None)

    Returns:
        XGBRegressor configurado
    """
    default_params = {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "reg_alpha": 0.1,      # L1 regularization
        "reg_lambda": 1.0,     # L2 regularization
        "random_state": 42,
        "n_jobs": -1,          # Usa todos os cores disponíveis
        "tree_method": "hist", # Mais eficiente para datasets grandes
        "verbosity": 1,
    }

    if params:
        default_params.update(params)

    model = xgb.XGBRegressor(**default_params)
    logger.info(f"Modelo XGBoost criado com parâmetros: {default_params}")
    return model


def train_model(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame = None,
    params: dict = None
) -> Tuple[xgb.XGBRegressor, List[str]]:
    """
    Treina o modelo XGBoost global.

    O modelo recebe todas as séries concatenadas em um único DataFrame,
    aprendendo padrões que se aplicam a todas as combinações store×item.

    Args:
        df_train: DataFrame de treino com features
        df_val: DataFrame de validação para early stopping (opcional)
        params: hiperparâmetros customizados

    Returns:
        (model, feature_columns)
    """
    logger.info("=" * 50)
    logger.info("INICIANDO TREINAMENTO DO MODELO GLOBAL")
    logger.info("=" * 50)

    # Preparar features de treino
    X_train, y_train = prepare_features(df_train)

    # Preparar validação (para early stopping, se fornecida)
    eval_set = None
    if df_val is not None:
        X_val, y_val = prepare_features(df_val)
        eval_set = [(X_train, y_train), (X_val, y_val)]
        logger.info(f"Early stopping ativado com conjunto de validação")

    model = build_model(params)

    # Treinamento
    logger.info(f"Treinando com {len(X_train):,} amostras de {X_train.shape[1]} features...")

    fit_params = {}
    if eval_set:
        fit_params["eval_set"] = eval_set
        fit_params["verbose"] = 50  # Log a cada 50 iterações

    model.fit(X_train, y_train, **fit_params)

    logger.info("✅ Treinamento concluído!")
    logger.info(f"   Árvores treinadas: {model.n_estimators}")

    return model, FEATURE_COLUMNS


def save_model(model: xgb.XGBRegressor, filepath: str) -> None:
    """
    Salva o modelo treinado em disco.

    Usamos joblib para serialização (mais rápido que pickle para arrays numpy).
    O modelo XGBoost também pode ser salvo em formato nativo .json,
    que é mais portável entre versões.

    Args:
        model: modelo treinado
        filepath: caminho de destino
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    if filepath.endswith(".json"):
        model.save_model(filepath)
    else:
        joblib.dump(model, filepath)

    logger.info(f"✅ Modelo salvo em: {filepath}")


def load_model(filepath: str) -> xgb.XGBRegressor:
    """
    Carrega um modelo salvo anteriormente.

    Args:
        filepath: caminho do modelo salvo

    Returns:
        Modelo carregado
    """
    if filepath.endswith(".json"):
        model = xgb.XGBRegressor()
        model.load_model(filepath)
    else:
        model = joblib.load(filepath)

    logger.info(f"Modelo carregado de: {filepath}")
    return model


if __name__ == "__main__":
    import sys
    sys.path.append(".")
    from load_data import load_raw_data
    from validation import run_all_validations
    from feature_engineering import add_calendar_features, add_lag_features, add_rolling_features

    # Carregar e processar dados
    df = load_raw_data("data/raw/train.csv")
    run_all_validations(df)

    df = add_calendar_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)

    # Split temporal
    df_train, df_test = temporal_train_test_split(df)

    # Treinar
    model, features = train_model(df_train)

    # Salvar
    save_model(model, "models/xgboost_global.json")
    print("\n✅ Modelo treinado e salvo!")
