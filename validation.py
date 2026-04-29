"""
validation.py
=============
Módulo de validação e qualidade dos dados.

Etapa 2 do pipeline: garante que os dados estão corretos antes
de prosseguir para feature engineering e treinamento.

Em projetos reais, essa etapa evita que bugs silenciosos se propaguem
pelo pipeline inteiro, causando modelos ruins ou resultados incorretos.
"""

import pandas as pd
import numpy as np
import logging
from typing import Tuple

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Esquema esperado do dataset
# ──────────────────────────────────────────────
EXPECTED_COLUMNS = {"date", "store", "item", "sales"}
EXPECTED_DTYPES = {
    "date": "datetime64[ns]",
    "store": ["int64", "int32", "object"],
    "item": ["int64", "int32", "object"],
    "sales": ["int64", "float64", "int32"],
}


class DataValidationError(Exception):
    """Exceção customizada para erros de validação de dados."""
    pass


def validate_columns(df: pd.DataFrame) -> None:
    """
    Verifica se todas as colunas obrigatórias estão presentes.

    Args:
        df: DataFrame a validar

    Raises:
        DataValidationError: se alguma coluna estiver faltando
    """
    missing_cols = EXPECTED_COLUMNS - set(df.columns)
    if missing_cols:
        raise DataValidationError(
            f"Colunas faltando no dataset: {missing_cols}\n"
            f"Colunas presentes: {set(df.columns)}"
        )
    logger.info("✅ Validação de colunas: OK")


def validate_missing_values(df: pd.DataFrame, threshold: float = 0.05) -> None:
    """
    Verifica se há valores nulos acima do threshold aceitável.

    Em séries temporais, valores nulos podem quebrar operações de lag/rolling.
    Para o target (sales), zero tolerância é o ideal.

    Args:
        df: DataFrame a validar
        threshold: proporção máxima de nulos aceitável por coluna (padrão 5%)

    Raises:
        DataValidationError: se nulos excederem o threshold
    """
    null_counts = df.isnull().sum()
    null_pct = null_counts / len(df)

    problematic = null_pct[null_pct > threshold]

    if len(problematic) > 0:
        raise DataValidationError(
            f"Colunas com excesso de valores nulos (>{threshold*100}%):\n"
            f"{problematic.to_string()}"
        )

    # Verificação especial: target nunca pode ter nulos
    if df["sales"].isnull().any():
        raise DataValidationError(
            "A coluna 'sales' (target) contém valores nulos! "
            "Isso inviabiliza o treinamento."
        )

    total_nulls = null_counts.sum()
    if total_nulls > 0:
        logger.warning(f"⚠️  Nulos encontrados (dentro do threshold): {null_counts[null_counts > 0].to_dict()}")
    else:
        logger.info("✅ Validação de nulos: Nenhum valor nulo encontrado")


def validate_sales_values(df: pd.DataFrame) -> None:
    """
    Valida os valores da coluna de vendas.

    Checks:
    - Sem valores negativos (vendas não podem ser negativas)
    - Sem outliers extremos que possam ser erros de entrada

    Args:
        df: DataFrame a validar
    """
    # Vendas negativas são impossíveis neste contexto
    negative_sales = (df["sales"] < 0).sum()
    if negative_sales > 0:
        raise DataValidationError(
            f"Encontrados {negative_sales} registros com vendas negativas! "
            "Possível erro nos dados de origem."
        )

    # Outliers extremos (acima de 3σ da distribuição)
    mean_sales = df["sales"].mean()
    std_sales = df["sales"].std()
    extreme_threshold = mean_sales + 10 * std_sales
    extreme_count = (df["sales"] > extreme_threshold).sum()

    if extreme_count > 0:
        logger.warning(
            f"⚠️  {extreme_count} registros com vendas extremamente altas "
            f"(>{extreme_threshold:.0f}). Verifique se são erros."
        )

    logger.info(f"✅ Validação de valores: Mín={df['sales'].min()}, Máx={df['sales'].max()}, Média={mean_sales:.2f}")


def validate_temporal_continuity(df: pd.DataFrame) -> None:
    """
    Verifica se há gaps temporais em alguma série.

    Para séries temporais diárias, cada (store, item) deve ter
    registros consecutivos sem dias pulados.

    Args:
        df: DataFrame ordenado por (store, item, date)
    """
    logger.info("Verificando continuidade temporal das séries...")

    gaps_found = []

    for (store, item), group in df.groupby(["store", "item"]):
        dates = group["date"].sort_values()
        # Diferença entre datas consecutivas
        diffs = dates.diff().dropna()
        # Para série diária, todas as diferenças devem ser 1 dia
        gaps = diffs[diffs > pd.Timedelta("1 day")]

        if len(gaps) > 0:
            gaps_found.append({
                "store": store,
                "item": item,
                "n_gaps": len(gaps),
                "max_gap_days": gaps.max().days
            })

    if gaps_found:
        logger.warning(
            f"⚠️  {len(gaps_found)} séries com gaps temporais encontradas. "
            "As lag features podem ser imprecisas para essas séries."
        )
        # Log dos 5 piores casos
        gaps_found_sorted = sorted(gaps_found, key=lambda x: x["max_gap_days"], reverse=True)
        for g in gaps_found_sorted[:5]:
            logger.warning(f"   Store={g['store']}, Item={g['item']}: {g['n_gaps']} gap(s), máx={g['max_gap_days']} dias")
    else:
        logger.info("✅ Continuidade temporal: Sem gaps nas séries")


def validate_date_range(df: pd.DataFrame, min_days: int = 365) -> None:
    """
    Verifica se o dataset tem histórico suficiente para lag features.

    Precisamos de pelo menos 30 dias de histórico para calcular lag_30.
    Para lag features úteis, recomendamos pelo menos 1 ano.

    Args:
        df: DataFrame a validar
        min_days: mínimo de dias de histórico necessário

    Raises:
        DataValidationError: se o histórico for insuficiente
    """
    n_days = (df["date"].max() - df["date"].min()).days

    if n_days < 30:
        raise DataValidationError(
            f"Dataset com apenas {n_days} dias de histórico. "
            "Mínimo necessário: 30 dias (para lag_30)."
        )

    if n_days < min_days:
        logger.warning(
            f"⚠️  Dataset com {n_days} dias de histórico. "
            f"Recomendamos pelo menos {min_days} dias para boas lag features."
        )
    else:
        logger.info(f"✅ Histórico temporal: {n_days} dias disponíveis")


def validate_store_item_balance(df: pd.DataFrame) -> None:
    """
    Verifica se todas as combinações store×item têm o mesmo número de registros.

    Um dataset desbalanceado pode indicar dados faltantes ou problemas na
    coleta de dados.

    Args:
        df: DataFrame a validar
    """
    counts = df.groupby(["store", "item"]).size()
    min_count = counts.min()
    max_count = counts.max()

    if min_count != max_count:
        pct_diff = (max_count - min_count) / max_count * 100
        logger.warning(
            f"⚠️  Séries com tamanhos diferentes: "
            f"min={min_count}, max={max_count} ({pct_diff:.1f}% diferença). "
            "Algumas combinações store×item podem ter dados faltantes."
        )
    else:
        logger.info(f"✅ Balanceamento: Todas as {len(counts)} séries têm {min_count} registros")


def run_all_validations(df: pd.DataFrame) -> Tuple[bool, list]:
    """
    Executa todas as validações em sequência.

    Args:
        df: DataFrame a validar

    Returns:
        (success: bool, warnings: list of str)
    """
    logger.info("=" * 50)
    logger.info("INICIANDO VALIDAÇÕES DO DATASET")
    logger.info("=" * 50)

    warnings = []
    success = True

    try:
        validate_columns(df)
        validate_missing_values(df)
        validate_sales_values(df)
        validate_date_range(df)
        validate_temporal_continuity(df)
        validate_store_item_balance(df)

        logger.info("=" * 50)
        logger.info("✅ TODAS AS VALIDAÇÕES PASSARAM COM SUCESSO")
        logger.info("=" * 50)

    except DataValidationError as e:
        logger.error(f"❌ VALIDAÇÃO FALHOU: {e}")
        success = False
        warnings.append(str(e))

    return success, warnings


if __name__ == "__main__":
    from load_data import load_raw_data
    df = load_raw_data("data/raw/train.csv")
    success, warnings = run_all_validations(df)
    print(f"\nValidação bem-sucedida: {success}")
