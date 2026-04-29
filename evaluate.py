"""
evaluate.py
===========
Módulo de avaliação, métricas e visualizações.

Responsável por:
1. Calcular MAE e RMSE no conjunto de teste
2. Gerar gráficos de previsão vs. real
3. Plotar importância das features
4. Análise SHAP para explicabilidade do modelo
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import xgboost as xgb
import shap
import logging
from typing import Tuple, Dict

from train_model import FEATURE_COLUMNS, prepare_features

logger = logging.getLogger(__name__)

# Estilo consistente para todos os gráficos
plt.style.use("seaborn-v0_8-whitegrid")
COLORS = {
    "actual": "#2196F3",
    "predicted": "#FF5722",
    "train": "#4CAF50",
    "test": "#9C27B0",
}


def calculate_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calcula as métricas de avaliação do modelo.

    Métricas:
    - MAE (Mean Absolute Error): erro médio absoluto em unidades de venda.
      Interpretação: "Em média, o modelo erra X unidades por dia."
    - RMSE (Root Mean Squared Error): similar ao MAE mas penaliza mais
      os erros grandes. Útil quando erros grandes são especialmente custosos.
    - MAPE (Mean Absolute Percentage Error): erro percentual médio.
      Atenção: não usar quando y_true contém zeros!

    Args:
        y_true: valores reais
        y_pred: valores previstos pelo modelo

    Returns:
        dicionário com as métricas
    """
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))

    # MAPE só quando não há zeros no target
    if (y_true > 0).all():
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    else:
        mape = None
        logger.warning("MAPE não calculado: y_true contém zeros.")

    metrics = {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "MAPE": round(mape, 2) if mape else "N/A",
    }

    return metrics


def calculate_seasonal_naive_baseline(
    df_test: pd.DataFrame,
    y_test: pd.Series,
    lag_column: str = "lag_7",
) -> Dict[str, float]:
    """
    Avalia um baseline sazonal simples usando as vendas de 7 dias atras.

    Esse baseline e forte para varejo porque captura o padrao semanal sem
    nenhum treinamento. O modelo global deve superar essa referencia para
    justificar sua complexidade.
    """
    if lag_column not in df_test.columns:
        raise ValueError(f"Coluna de baseline ausente: {lag_column}")

    y_baseline = df_test.loc[y_test.index, lag_column].fillna(y_test.mean()).values
    return calculate_metrics(y_test, y_baseline)


def evaluate_model(
    model: xgb.XGBRegressor,
    df_test: pd.DataFrame,
    output_dir: str = "outputs"
) -> Dict[str, float]:
    """
    Avalia o modelo no conjunto de teste e imprime os resultados.

    Args:
        model: modelo treinado
        df_test: DataFrame de teste com features
        output_dir: pasta para salvar os gráficos

    Returns:
        dicionário com métricas
    """
    os.makedirs(output_dir, exist_ok=True)

    X_test, y_test = prepare_features(df_test)
    y_pred = model.predict(X_test)

    # Garantir que previsões sejam não-negativas
    y_pred = np.maximum(y_pred, 0)

    metrics = calculate_metrics(y_test, y_pred)
    baseline_metrics = calculate_seasonal_naive_baseline(df_test, y_test)
    model_rmse = float(metrics["RMSE"])
    baseline_rmse = float(baseline_metrics["RMSE"])
    rmse_gain_pct = (
        (baseline_rmse - model_rmse) / baseline_rmse * 100
        if baseline_rmse else 0.0
    )

    print("\n" + "=" * 50)
    print("📊 RESULTADOS DA AVALIAÇÃO")
    print("=" * 50)
    print(f"  MAE  (Mean Absolute Error):  {metrics['MAE']:.4f} unidades")
    print(f"  RMSE (Root Mean Sq. Error):  {metrics['RMSE']:.4f} unidades")
    print(f"  MAPE (Mean Abs. Pct. Error): {metrics['MAPE']}%")
    print("-" * 50)
    print("  Baseline sazonal (lag_7)")
    print(f"  MAE baseline:             {baseline_metrics['MAE']:.4f} unidades")
    print(f"  RMSE baseline:            {baseline_metrics['RMSE']:.4f} unidades")
    print(f"  Ganho RMSE vs baseline:   {rmse_gain_pct:.2f}%")
    print("=" * 50)
    print(f"  Conjunto de teste: {len(y_test):,} amostras")
    print(f"  Período: {df_test['date'].min().date()} → {df_test['date'].max().date()}")
    print("=" * 50)

    metrics_report = {
        "model": "XGBoost Global",
        "model_MAE": metrics["MAE"],
        "model_RMSE": metrics["RMSE"],
        "model_MAPE": metrics["MAPE"],
        "baseline": "Seasonal Naive lag_7",
        "baseline_MAE": baseline_metrics["MAE"],
        "baseline_RMSE": baseline_metrics["RMSE"],
        "baseline_MAPE": baseline_metrics["MAPE"],
        "rmse_gain_pct": round(rmse_gain_pct, 2),
        "n_test_samples": len(y_test),
    }
    pd.DataFrame([metrics_report]).to_csv(
        os.path.join(output_dir, "metrics.csv"), index=False
    )

    return metrics, y_test, y_pred


def plot_sales_overview(df: pd.DataFrame, output_dir: str = "outputs") -> None:
    """
    Plota a série temporal de vendas agregada (total de todas as lojas).

    Objetivo: visualizar tendência e sazonalidade geral do dataset.

    Args:
        df: DataFrame completo com coluna 'date' e 'sales'
        output_dir: pasta para salvar o gráfico
    """
    os.makedirs(output_dir, exist_ok=True)

    # Agregar vendas diárias totais
    daily_sales = df.groupby("date")["sales"].sum().reset_index()

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    fig.suptitle("Visão Geral das Vendas — Todas as Lojas e Produtos", fontsize=14, fontweight="bold")

    # Gráfico 1: Série completa
    axes[0].plot(daily_sales["date"], daily_sales["sales"],
                 color=COLORS["actual"], linewidth=0.8, alpha=0.8)
    axes[0].set_title("Vendas Diárias Totais (todas as lojas × produtos)")
    axes[0].set_xlabel("Data")
    axes[0].set_ylabel("Total de Vendas")
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[0].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=45)

    # Gráfico 2: Média por dia da semana
    df_copy = df.copy()
    df_copy["day_of_week"] = df_copy["date"].dt.dayofweek
    weekly_pattern = df_copy.groupby("day_of_week")["sales"].mean()
    day_names = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"]

    bars = axes[1].bar(day_names, weekly_pattern.values,
                       color=[COLORS["actual"] if i < 5 else COLORS["predicted"] for i in range(7)],
                       alpha=0.8, edgecolor="white")
    axes[1].set_title("Média de Vendas por Dia da Semana")
    axes[1].set_xlabel("Dia da Semana")
    axes[1].set_ylabel("Média de Vendas")

    for bar, val in zip(bars, weekly_pattern.values):
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
                     f"{val:.1f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    save_path = os.path.join(output_dir, "1_sales_overview.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"✅ Gráfico salvo: {save_path}")


def plot_forecast_vs_actual(
    df_test: pd.DataFrame,
    y_pred: np.ndarray,
    store: int = 1,
    item: int = 1,
    output_dir: str = "outputs"
) -> None:
    """
    Plota previsão vs. valores reais para uma série específica.

    Seleciona uma combinação store×item para visualização detalhada,
    mostrando o quão bem o modelo captura os padrões da série.

    Args:
        df_test: DataFrame de teste
        y_pred: previsões do modelo (alinhadas com df_test após dropna)
        store: ID da loja a visualizar
        item: ID do produto a visualizar
        output_dir: pasta para salvar o gráfico
    """
    os.makedirs(output_dir, exist_ok=True)

    # Filtrar para a série específica
    # Precisamos do DataFrame de teste sem NaN (o mesmo usado nas previsões)
    from train_model import FEATURE_COLUMNS, TARGET_COLUMN
    cols = FEATURE_COLUMNS + [TARGET_COLUMN, "date"]
    df_eval = df_test[cols].dropna().copy()
    df_eval["prediction"] = y_pred

    mask = (df_eval["store"] == store) & (df_eval["item"] == item)
    series_df = df_eval[mask].sort_values("date")

    if len(series_df) == 0:
        logger.warning(f"Série Store={store}, Item={item} não encontrada no teste.")
        return

    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(series_df["date"], series_df["sales"],
            label="Real", color=COLORS["actual"], linewidth=2, alpha=0.9)
    ax.plot(series_df["date"], series_df["prediction"],
            label="Previsão (XGBoost)", color=COLORS["predicted"],
            linewidth=2, linestyle="--", alpha=0.9)

    # Área de erro
    ax.fill_between(
        series_df["date"],
        series_df["sales"],
        series_df["prediction"],
        alpha=0.2,
        color="gray",
        label="Erro"
    )

    mae_series = np.mean(np.abs(series_df["sales"] - series_df["prediction"]))
    ax.set_title(
        f"Previsão vs. Real — Loja {store}, Produto {item}\n"
        f"MAE nesta série: {mae_series:.2f} unidades",
        fontsize=12
    )
    ax.set_xlabel("Data")
    ax.set_ylabel("Vendas")
    ax.legend(fontsize=10)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"2_forecast_store{store}_item{item}.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"✅ Gráfico salvo: {save_path}")


def plot_feature_importance(
    model: xgb.XGBRegressor,
    feature_names: list,
    output_dir: str = "outputs",
    top_n: int = 20
) -> None:
    """
    Plota a importância das features segundo o XGBoost (gain).

    'gain' mede a melhoria total de acurácia que cada feature traz
    em todas as árvores. É a métrica mais informativa de importância.

    Args:
        model: modelo treinado
        feature_names: lista de nomes das features
        output_dir: pasta para salvar o gráfico
        top_n: número de top features a mostrar
    """
    os.makedirs(output_dir, exist_ok=True)

    # Importância por 'gain' (mais interpretável que 'weight')
    importance_dict = model.get_booster().get_score(importance_type="gain")

    # Criar DataFrame com importâncias
    importance_df = pd.DataFrame(
        list(importance_dict.items()),
        columns=["feature", "importance"]
    ).sort_values("importance", ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(10, 8))

    bars = ax.barh(
        importance_df["feature"],
        importance_df["importance"],
        color=COLORS["actual"],
        alpha=0.8,
        edgecolor="white"
    )

    ax.set_title(f"Feature Importance (XGBoost Gain) — Top {top_n}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance (Gain)")
    ax.set_ylabel("Feature")

    # Adicionar valores nas barras
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.01, bar.get_y() + bar.get_height()/2.,
                f"{width:.1f}", ha="left", va="center", fontsize=8)

    plt.tight_layout()
    save_path = os.path.join(output_dir, "3_feature_importance.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"✅ Gráfico salvo: {save_path}")


def plot_shap_analysis(
    model: xgb.XGBRegressor,
    X_sample: pd.DataFrame,
    output_dir: str = "outputs",
    max_display: int = 15,
    sample_size: int = 1000
) -> None:
    """
    Análise SHAP (SHapley Additive exPlanations) para explicabilidade.

    SHAP explica QUANTO cada feature contribuiu para cada previsão individual,
    diferente do feature importance global que só mostra a importância média.

    Gráficos gerados:
    1. Summary plot: distribuição do impacto de cada feature
    2. Bar plot: importância média SHAP (alternativa ao gain)

    Args:
        model: modelo treinado
        X_sample: DataFrame de features (amostra para eficiência)
        output_dir: pasta para salvar gráficos
        max_display: número de features no gráfico
        sample_size: número de amostras para o SHAP (mais rápido)
    """
    os.makedirs(output_dir, exist_ok=True)

    # Amostragem para eficiência (SHAP é O(n²) em alguns cálculos)
    if len(X_sample) > sample_size:
        X_shap = X_sample.sample(n=sample_size, random_state=42)
        logger.info(f"SHAP: usando amostra de {sample_size} linhas para eficiência")
    else:
        X_shap = X_sample

    logger.info("Calculando valores SHAP (pode levar alguns segundos)...")

    # TreeExplainer é otimizado para modelos baseados em árvores (como XGBoost)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_shap)

    # ─── Gráfico 1: Summary Plot ────────────────────────────
    # Mostra distribuição do impacto SHAP de cada feature.
    # Cada ponto = uma amostra. Cor = valor da feature (vermelho = alto, azul = baixo).
    # Posição X = impacto na previsão (positivo = aumenta vendas, negativo = diminui).
    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values,
        X_shap,
        max_display=max_display,
        show=False
    )
    plt.title("SHAP Summary Plot — Impacto de Cada Feature na Previsão", fontsize=12)
    plt.tight_layout()
    save_path = os.path.join(output_dir, "4_shap_summary.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"✅ SHAP summary plot salvo: {save_path}")

    # ─── Gráfico 2: SHAP Bar Plot ────────────────────────────
    # Importância média absoluta dos valores SHAP por feature.
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values,
        X_shap,
        plot_type="bar",
        max_display=max_display,
        show=False
    )
    plt.title("SHAP Feature Importance (Mean |SHAP|)", fontsize=12)
    plt.tight_layout()
    save_path = os.path.join(output_dir, "5_shap_importance.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"✅ SHAP importance plot salvo: {save_path}")


if __name__ == "__main__":
    import sys
    sys.path.append(".")
    from load_data import load_raw_data
    from feature_engineering import add_calendar_features, add_lag_features, add_rolling_features
    from train_model import temporal_train_test_split, train_model, load_model, prepare_features

    df = load_raw_data("data/raw/train.csv")
    df = add_calendar_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)

    df_train, df_test = temporal_train_test_split(df)
    model = load_model("models/xgboost_global.json")

    metrics, y_test, y_pred = evaluate_model(model, df_test)
    plot_sales_overview(df)
    plot_forecast_vs_actual(df_test, y_pred)
    plot_feature_importance(model, FEATURE_COLUMNS)

    X_test, _ = prepare_features(df_test)
    plot_shap_analysis(model, X_test)

    print("\n✅ Avaliação completa! Gráficos salvos em outputs/")
