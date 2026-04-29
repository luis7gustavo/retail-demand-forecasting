#!/usr/bin/env python3
"""
setup_project.py
================
Script de configuração inicial do projeto.

Execute uma vez ao clonar o repositório:
    python setup_project.py

O que faz:
1. Cria toda a estrutura de diretórios
2. Verifica se o dataset está presente
3. Verifica as dependências instaladas
"""

import os
import sys

try:
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
except AttributeError:
    pass


def create_dirs():
    """Cria a estrutura de diretórios do projeto."""
    dirs = [
        "data/raw",
        "data/processed",
        "models",
        "outputs",
        "notebooks",
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"  ✅ {d}/")

    print("\n📁 Estrutura de diretórios criada com sucesso!")


def check_dataset():
    """Verifica se o dataset está presente."""
    dataset_path = "data/raw/train.csv"
    if os.path.exists(dataset_path):
        import pandas as pd
        df = pd.read_csv(dataset_path, nrows=5)
        print(f"\n✅ Dataset encontrado em: {dataset_path}")
        print(f"   Colunas: {list(df.columns)}")
    else:
        print(f"\n⚠️  Dataset NÃO encontrado em: {dataset_path}")
        print("   Por favor, baixe o dataset em:")
        print("   https://www.kaggle.com/c/demand-forecasting-kernels-only/data")
        print(f"   E coloque o arquivo train.csv em: {dataset_path}")


def check_dependencies():
    """Verifica se as dependências estão instaladas."""
    print("\n🔍 Verificando dependências...")
    required = [
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("xgboost", "xgboost"),
        ("sklearn", "scikit-learn"),
        ("matplotlib", "matplotlib"),
        ("seaborn", "seaborn"),
        ("shap", "shap"),
        ("holidays", "holidays"),
        ("joblib", "joblib"),
    ]
    all_ok = True
    for module, package in required:
        try:
            __import__(module)
            print(f"  ✅ {package}")
        except ImportError:
            print(f"  ❌ {package} — NÃO instalado")
            all_ok = False

    if not all_ok:
        print("\n⚠️  Instale as dependências faltando com:")
        print("   pip install -r requirements.txt")
    else:
        print("\n✅ Todas as dependências instaladas!")


if __name__ == "__main__":
    print("=" * 50)
    print("🚀 SETUP — Retail Demand Forecasting")
    print("=" * 50)

    print("\n📁 Criando estrutura de diretórios...")
    create_dirs()

    check_dataset()
    check_dependencies()

    print("\n" + "=" * 50)
    print("Para rodar o pipeline completo:")
    print("  python pipeline.py --skip-shap")
    print("=" * 50)
