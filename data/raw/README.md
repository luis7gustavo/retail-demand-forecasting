# Raw Dataset

This folder is reserved for the Store Item Demand Forecasting dataset.

Expected files:

- `train.csv`
- `test.csv`
- `sample_submission.csv`

The project expects `train.csv` with this schema:

```text
date,store,item,sales
```

Source:

- Kaggle challenge: https://www.kaggle.com/c/demand-forecasting-kernels-only
- Public mirror used for local setup: https://github.com/nimanov/Demand-Forecasting-using-LightGBM

Raw CSV files are intentionally ignored by Git to avoid versioning dataset
artifacts. Download them locally and place them in this folder before running
the full pipeline:

```powershell
python pipeline.py --data-path data\raw\train.csv --skip-shap
```
