"""
pipeline.py
===========
Pipeline completo end-to-end do projeto de Demand Forecasting.

Este é o arquivo principal que orquestra todas as etapas:
  1. Ingestão de dados
  2. Validação
  3. Feature engineering
  4. Split temporal
  5. Treinamento
  6. Avaliação
  7. Visualizações
  8. SHAP
  9. Previsão futura (próximos 30 dias)

Execute com:
    python src/pipeline.py

Ou com opções:
    python src/pipeline.py --data-path data/raw/train.csv
    python src/pipeline.py --skip-shap  (mais rápido)
"""

import os
import sys
import argparse
import logging
import pandas as pd
import numpy as np
from datetime import datetime

try:
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
except AttributeError:
    pass

# Adicionar o diretório src ao path para imports relativos
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from load_data import load_raw_data, save_processed_data, get_dataset_info
from validation import run_all_validations
from feature_engineering import (
    add_calendar_features,
    add_lag_features,
    add_rolling_features,
)
from train_model import (
    temporal_train_test_split,
    train_model,
    save_model,
    prepare_features,
    FEATURE_COLUMNS,
)
from evaluate import (
    evaluate_model,
    plot_sales_overview,
    plot_forecast_vs_actual,
    plot_feature_importance,
    plot_shap_analysis,
)

# ──────────────────────────────────────────────
# Configuração de logging
# ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("pipeline.log", mode="w"),
    ]
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Configurações padrão do pipeline
# ──────────────────────────────────────────────
DEFAULT_CONFIG = {
    "data_path": "data/raw/train.csv",
    "processed_path": "data/processed/features.csv",
    "model_path": "models/xgboost_global.json",
    "output_dir": "outputs",
    "test_months": 3,
    "lag_days": [7, 14, 30],
    "rolling_windows": [7, 30],
    "run_shap": True,
    "future_days": 30,
}


def create_directory_structure() -> None:
    """
    Cria a estrutura de diretórios do projeto se não existir.
    """
    dirs = [
        "data/raw",
        "data/processed",
        "models",
        "outputs",
        "notebooks",
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    logger.info("✅ Estrutura de diretórios verificada/criada")


def predict_future(
    model,
    df: pd.DataFrame,
    n_days: int = 30,
    store: int = 1,
    item: int = 1,
) -> pd.DataFrame:
    """
    Gera previsões para os próximos N dias para uma série específica.

    Estratégia de previsão iterativa (recursive forecasting):
    1. Para o dia t+1, usamos as vendas reais históricas para calcular lags
    2. Para o dia t+2, usamos t+1 previsto + histórico real
    3. E assim por diante...

    Isso é chamado de "recursive forecasting" ou "multi-step ahead forecasting".

    Limitação: os erros se acumulam à medida que avançamos no futuro.
    Alternativa mais robusta: Direct forecasting (um modelo por horizonte).

    Args:
        model: modelo XGBoost treinado
        df: DataFrame histórico completo
        n_days: número de dias a prever
        store: ID da loja
        item: ID do produto

    Returns:
        DataFrame com colunas [date, store, item, predicted_sales]
    """
    import holidays as hol

    logger.info(f"Gerando previsão futura: {n_days} dias para Store={store}, Item={item}")

    # Filtrar histórico da série
    series_history = df[
        (df["store"] == store) & (df["item"] == item)
    ].sort_values("date").copy()

    if len(series_history) == 0:
        logger.error(f"Série Store={store}, Item={item} não encontrada.")
        return pd.DataFrame()

    last_date = series_history["date"].max()
    us_holidays = hol.country_holidays("US")

    # Coletar histórico de vendas para calcular lags
    sales_history = series_history["sales"].tolist()
    dates_history = series_history["date"].tolist()

    predictions = []

    for i in range(1, n_days + 1):
        future_date = last_date + pd.Timedelta(days=i)

        # ─── Features de calendário ──────────────────────────
        features = {
            "store": store,
            "item": item,
            "day_of_week": future_date.dayofweek,
            "month": future_date.month,
            "week_of_year": future_date.isocalendar()[1],
            "year": future_date.year,
            "day_of_month": future_date.day,
            "quarter": (future_date.month - 1) // 3 + 1,
            "is_weekend": int(future_date.dayofweek >= 5),
            "is_month_start": int(future_date.day == 1),
            "is_month_end": int(future_date == future_date + pd.offsets.MonthEnd(0)),
            "is_holiday": int(future_date.date() in us_holidays),
        }

        # ─── Lag features ────────────────────────────────────
        # Usamos as vendas históricas + previsões anteriores
        all_sales = sales_history.copy()

        for lag in [7, 14, 30]:
            if len(all_sales) >= lag:
                features[f"lag_{lag}"] = all_sales[-lag]
            else:
                features[f"lag_{lag}"] = np.mean(all_sales)  # fallback

        # ─── Rolling features (shift(1) já está implícito) ───
        if len(all_sales) >= 7:
            features["rolling_mean_7"] = np.mean(all_sales[-7:])
        else:
            features["rolling_mean_7"] = np.mean(all_sales)

        if len(all_sales) >= 30:
            features["rolling_mean_30"] = np.mean(all_sales[-30:])
        else:
            features["rolling_mean_30"] = np.mean(all_sales)

        # ─── Previsão ────────────────────────────────────────
        X_future = pd.DataFrame([features])[FEATURE_COLUMNS]
        pred = model.predict(X_future)[0]
        pred = max(0, pred)  # Vendas não podem ser negativas

        # Adicionar previsão ao histórico para o próximo lag
        sales_history.append(pred)

        predictions.append({
            "date": future_date,
            "store": store,
            "item": item,
            "predicted_sales": round(pred, 2),
        })

    df_future = pd.DataFrame(predictions)
    logger.info(f"✅ Previsão futura gerada: {len(df_future)} dias")
    logger.info(f"   Período: {df_future['date'].min().date()} → {df_future['date'].max().date()}")
    logger.info(f"   Média prevista: {df_future['predicted_sales'].mean():.2f} unidades/dia")

    return df_future


def plot_future_forecast(
    df_history: pd.DataFrame,
    df_future: pd.DataFrame,
    store: int,
    item: int,
    output_dir: str = "outputs",
) -> None:
    """
    Plota o histórico recente + previsão futura.

    Args:
        df_history: dados históricos
        df_future: previsões futuras
        store, item: identificadores da série
        output_dir: pasta de saída
    """
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    os.makedirs(output_dir, exist_ok=True)

    # Últimos 90 dias de histórico para contexto
    series = df_history[
        (df_history["store"] == store) &
        (df_history["item"] == item)
    ].sort_values("date").tail(90)

    fig, ax = plt.subplots(figsize=(14, 5))

    # Histórico
    ax.plot(series["date"], series["sales"],
            color="#2196F3", linewidth=2, label="Histórico real", alpha=0.9)

    # Previsão futura
    ax.plot(df_future["date"], df_future["predicted_sales"],
            color="#FF5722", linewidth=2.5, linestyle="--",
            label=f"Previsão ({len(df_future)} dias)", alpha=0.9)

    # Linha divisória
    cutoff = series["date"].max()
    ax.axvline(x=cutoff, color="gray", linestyle=":", alpha=0.7, label="Hoje")
    ax.axvspan(df_future["date"].min(), df_future["date"].max(),
               alpha=0.05, color="orange", label="Período de previsão")

    ax.set_title(
        f"Previsão de Demanda — Loja {store}, Produto {item}\n"
        f"Próximos {len(df_future)} dias",
        fontsize=13, fontweight="bold"
    )
    ax.set_xlabel("Data")
    ax.set_ylabel("Vendas (unidades)")
    ax.legend(fontsize=10)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"6_future_forecast_store{store}_item{item}.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"✅ Gráfico de previsão futura salvo: {save_path}")


def run_pipeline(config: dict = None) -> dict:
    """
    Executa o pipeline completo de demand forecasting.

    Args:
        config: dicionário de configurações (usa DEFAULT_CONFIG se None)

    Returns:
        dicionário com métricas e resultados
    """
    if config is None:
        config = DEFAULT_CONFIG

    start_time = datetime.now()

    print("\n" + "🚀 " * 20)
    print("  RETAIL DEMAND FORECASTING — GLOBAL TIME SERIES MODEL")
    print("🚀 " * 20 + "\n")

    # ──────────────────────────────────────────────────────
    # ETAPA 0: Criar estrutura de diretórios
    # ──────────────────────────────────────────────────────
    create_directory_structure()

    # ──────────────────────────────────────────────────────
    # ETAPA 1: Ingestão de dados
    # ──────────────────────────────────────────────────────
    print("\n📥 ETAPA 1: Ingestão de Dados")
    print("-" * 40)
    df = load_raw_data(config["data_path"])
    info = get_dataset_info(df)
    print(f"   Lojas: {info['n_stores']} | Produtos: {info['n_items']} | Séries: {info['n_series']}")
    print(f"   Período: {info['date_min'].date()} → {info['date_max'].date()} ({info['n_days']} dias)")
    print(f"   Total de registros: {info['n_rows']:,}")

    # ──────────────────────────────────────────────────────
    # ETAPA 2: Validação
    # ──────────────────────────────────────────────────────
    print("\n✅ ETAPA 2: Validação dos Dados")
    print("-" * 40)
    success, warnings = run_all_validations(df)
    if not success:
        raise RuntimeError(f"Validação falhou: {warnings}")

    # ──────────────────────────────────────────────────────
    # ETAPA 3: Feature Engineering
    # ──────────────────────────────────────────────────────
    print("\n🔧 ETAPA 3: Feature Engineering")
    print("-" * 40)

    print("  → Features de calendário...")
    df = add_calendar_features(df)

    print("  → Lag features (lag_7, lag_14, lag_30)...")
    df = add_lag_features(df, lag_days=config["lag_days"])

    print("  → Rolling features (mean_7, mean_30)...")
    df = add_rolling_features(df, windows=config["rolling_windows"])

    total_features = len(FEATURE_COLUMNS)
    print(f"  Total de features para o modelo: {total_features}")

    # Salvar dataset processado
    save_processed_data(df, config["processed_path"])

    # ──────────────────────────────────────────────────────
    # ETAPA 4: Split Temporal
    # ──────────────────────────────────────────────────────
    print("\n📅 ETAPA 4: Split Temporal (sem shuffle!)")
    print("-" * 40)
    df_train, df_test = temporal_train_test_split(df, test_months=config["test_months"])

    # ──────────────────────────────────────────────────────
    # ETAPA 5: Treinamento
    # ──────────────────────────────────────────────────────
    print("\n🤖 ETAPA 5: Treinamento do Modelo Global (XGBoost)")
    print("-" * 40)
    model, features = train_model(df_train)
    save_model(model, config["model_path"])

    # ──────────────────────────────────────────────────────
    # ETAPA 6: Avaliação
    # ──────────────────────────────────────────────────────
    print("\n📊 ETAPA 6: Avaliação do Modelo")
    print("-" * 40)
    metrics, y_test, y_pred = evaluate_model(model, df_test, config["output_dir"])

    # ──────────────────────────────────────────────────────
    # ETAPA 7: Visualizações
    # ──────────────────────────────────────────────────────
    print("\n📈 ETAPA 7: Gerando Visualizações")
    print("-" * 40)

    print("  → Visão geral das vendas...")
    plot_sales_overview(df, config["output_dir"])

    print("  → Previsão vs. Real...")
    plot_forecast_vs_actual(df_test, y_pred, store=1, item=1, output_dir=config["output_dir"])

    print("  → Importância das features...")
    plot_feature_importance(model, FEATURE_COLUMNS, config["output_dir"])

    # ──────────────────────────────────────────────────────
    # ETAPA 8: SHAP (Explicabilidade)
    # ──────────────────────────────────────────────────────
    if config.get("run_shap", True):
        print("\n🔍 ETAPA 8: Análise SHAP (Explicabilidade)")
        print("-" * 40)
        X_test, _ = prepare_features(df_test)
        plot_shap_analysis(model, X_test, config["output_dir"])
    else:
        print("\n⏭️  ETAPA 8: SHAP pulado (--skip-shap)")

    # ──────────────────────────────────────────────────────
    # ETAPA 9: Previsão Futura
    # ──────────────────────────────────────────────────────
    print(f"\n🔮 ETAPA 9: Previsão Futura ({config['future_days']} dias)")
    print("-" * 40)
    df_future = predict_future(
        model, df, n_days=config["future_days"], store=1, item=1
    )
    plot_future_forecast(df, df_future, store=1, item=1, output_dir=config["output_dir"])

    # Salvar previsões futuras
    future_path = os.path.join(config["output_dir"], "future_predictions.csv")
    df_future.to_csv(future_path, index=False)
    print(f"  Previsões salvas em: {future_path}")

    # ──────────────────────────────────────────────────────
    # SUMÁRIO FINAL
    # ──────────────────────────────────────────────────────
    elapsed = datetime.now() - start_time

    print("\n" + "=" * 60)
    print("🏁 PIPELINE CONCLUÍDO COM SUCESSO!")
    print("=" * 60)
    print(f"  ⏱️  Tempo total: {elapsed.total_seconds():.1f} segundos")
    print(f"  📊 MAE:  {metrics['MAE']:.4f}")
    print(f"  📊 RMSE: {metrics['RMSE']:.4f}")
    print(f"  📂 Modelo salvo em: {config['model_path']}")
    print(f"  📂 Gráficos salvos em: {config['output_dir']}/")
    print(f"  📂 Log salvo em: pipeline.log")
    print("=" * 60)

    return {
        "metrics": metrics,
        "model_path": config["model_path"],
        "output_dir": config["output_dir"],
    }


def parse_args():
    """Parseia argumentos de linha de comando."""
    parser = argparse.ArgumentParser(
        description="Retail Demand Forecasting — Global Time Series Model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data-path",
        default="data/raw/train.csv",
        help="Caminho para o arquivo train.csv (padrão: data/raw/train.csv)"
    )
    parser.add_argument(
        "--test-months",
        type=int,
        default=3,
        help="Meses reservados para teste (padrão: 3)"
    )
    parser.add_argument(
        "--skip-shap",
        action="store_true",
        help="Pular análise SHAP (mais rápido)"
    )
    parser.add_argument(
        "--future-days",
        type=int,
        default=30,
        help="Dias de previsão futura (padrão: 30)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    config = DEFAULT_CONFIG.copy()
    config["data_path"] = args.data_path
    config["test_months"] = args.test_months
    config["run_shap"] = not args.skip_shap
    config["future_days"] = args.future_days

    results = run_pipeline(config)
