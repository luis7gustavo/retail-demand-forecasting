"""
feature_engineering/
====================
Pacote de feature engineering para o projeto de demand forecasting.

Organizado em 3 módulos:
- calendar_features: features baseadas no calendário (dia da semana, mês, feriados)
- lag_features: valores passados da série temporal
- rolling_features: estatísticas de janelas móveis

Decisão de design: separar em módulos facilita testes unitários,
manutenção e reutilização em outros projetos.
"""

from .calendar_features import add_calendar_features
from .lag_features import add_lag_features
from .rolling_features import add_rolling_features

__all__ = [
    "add_calendar_features",
    "add_lag_features",
    "add_rolling_features",
]
