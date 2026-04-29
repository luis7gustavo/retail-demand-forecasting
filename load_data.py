"""
load_data.py
============
Módulo responsável pela ingestão e carregamento dos dados.

Etapa 1 do pipeline: Raw Data → DataFrame validado e ordenado.
"""

import os
import pandas as pd
import logging

# Configuração de logging para rastreabilidade
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def load_raw_data(filepath: str) -> pd.DataFrame:
    """
    Carrega o CSV bruto do Kaggle e realiza pré-processamento básico.

    Etapas:
    1. Leitura do CSV
    2. Parsing da coluna de data (str → datetime)
    3. Ordenação temporal (crucial para séries temporais!)
    4. Reset do índice

    Args:
        filepath: caminho para o arquivo train.csv

    Returns:
        DataFrame limpo e ordenado temporalmente
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset não encontrado em: {filepath}\n"
            "Baixe o dataset em: https://www.kaggle.com/c/demand-forecasting-kernels-only/data\n"
            "e coloque em data/raw/train.csv"
        )

    logger.info(f"Carregando dados de: {filepath}")
    df = pd.read_csv(filepath)

    logger.info(f"Shape inicial: {df.shape}")
    logger.info(f"Colunas encontradas: {list(df.columns)}")

    # --- Parsing de datas ---
    # Convertemos para datetime para poder extrair features de calendário
    df["date"] = pd.to_datetime(df["date"])
    logger.info("Datas convertidas para datetime com sucesso.")

    # --- Ordenação temporal ---
    # CRÍTICO para séries temporais: os dados devem estar em ordem cronológica.
    # Ordenamos por (store, item, date) para que as operações de lag/rolling
    # funcionem corretamente por série.
    df = df.sort_values(["store", "item", "date"]).reset_index(drop=True)
    logger.info("Dados ordenados por (store, item, date).")

    # Informações básicas do dataset
    logger.info(f"Período: {df['date'].min()} → {df['date'].max()}")
    logger.info(f"Lojas únicas: {df['store'].nunique()}")
    logger.info(f"Items únicos: {df['item'].nunique()}")
    logger.info(f"Total de registros: {len(df):,}")

    return df


def load_processed_data(filepath: str) -> pd.DataFrame:
    """
    Carrega dados já processados (com features de engenharia).

    Args:
        filepath: caminho para o arquivo parquet/csv processado

    Returns:
        DataFrame com todas as features
    """
    logger.info(f"Carregando dados processados de: {filepath}")

    if filepath.endswith(".parquet"):
        df = pd.read_parquet(filepath)
    else:
        df = pd.read_csv(filepath, parse_dates=["date"])

    logger.info(f"Dados processados carregados. Shape: {df.shape}")
    return df


def save_processed_data(df: pd.DataFrame, filepath: str) -> None:
    """
    Salva o DataFrame processado em disco para reutilização.

    Usamos Parquet por ser mais eficiente que CSV para DataFrames grandes.

    Args:
        df: DataFrame a ser salvo
        filepath: caminho de destino
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    if filepath.endswith(".parquet"):
        df.to_parquet(filepath, index=False)
    else:
        df.to_csv(filepath, index=False)

    logger.info(f"Dados salvos em: {filepath} ({df.shape[0]:,} linhas)")


def get_dataset_info(df: pd.DataFrame) -> dict:
    """
    Retorna um dicionário com informações resumidas do dataset.

    Args:
        df: DataFrame carregado

    Returns:
        dict com métricas descritivas
    """
    return {
        "n_rows": len(df),
        "n_stores": df["store"].nunique(),
        "n_items": df["item"].nunique(),
        "n_series": df.groupby(["store", "item"]).ngroups,
        "date_min": df["date"].min(),
        "date_max": df["date"].max(),
        "n_days": (df["date"].max() - df["date"].min()).days,
        "missing_values": df.isnull().sum().to_dict(),
        "sales_stats": df["sales"].describe().to_dict()
    }


if __name__ == "__main__":
    # Teste rápido de carregamento
    df = load_raw_data("data/raw/train.csv")
    info = get_dataset_info(df)
    print("\n=== INFORMAÇÕES DO DATASET ===")
    for k, v in info.items():
        print(f"  {k}: {v}")
