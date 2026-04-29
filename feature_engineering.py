"""Feature engineering facade for the retail demand pipeline.

The main pipeline imports from this module so the flat project structure remains
simple while each feature family stays in its own focused file.
"""

from calendar_features import add_calendar_features
from lag_features import add_lag_features
from rolling_features import add_rolling_features

__all__ = [
    "add_calendar_features",
    "add_lag_features",
    "add_rolling_features",
]
