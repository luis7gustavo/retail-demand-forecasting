"""
Generate a small, deterministic retail-demand dataset for portfolio demos.

The real project expects Kaggle's Store Item Demand Forecasting dataset. This
sample keeps the same schema so recruiters can run the pipeline without a
Kaggle download.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2016-01-01", periods=220, freq="D")
    rows = []

    for store in range(1, 4):
        for item in range(1, 6):
            base = 18 + store * 2.5 + item * 1.8
            trend = np.linspace(0, 3.5, len(dates))
            item_phase = item / 3

            for idx, date in enumerate(dates):
                weekly = 4.5 if date.dayofweek in (4, 5) else 0.0
                monthly = 2.0 * np.sin((date.dayofyear / 365) * 2 * np.pi + item_phase)
                noise = rng.normal(0, 1.8)
                sales = max(1, round(base + trend[idx] + weekly + monthly + noise))
                rows.append(
                    {
                        "date": date.strftime("%Y-%m-%d"),
                        "store": store,
                        "item": item,
                        "sales": int(sales),
                    }
                )

    output_dir = Path("sample_data")
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "train_sample.csv"
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"Sample dataset written to {output_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
