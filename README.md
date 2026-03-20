# Supply Chain ML Optimization

> Machine Learning based optimization models for supply chain and operations management — Phase 1: Demand Forecasting + Inventory Optimization.

---

## Overview

This project applies machine learning and mathematical optimization techniques to solve core supply chain problems. Phase 1 focuses on **demand forecasting** across 2,912 retail items and **inventory policy optimization** using EOQ and linear programming methods, trained and evaluated on the Dunnhumby retail dataset.

---

## Phase 1 — Demand Forecasting + Inventory Optimization

### Dataset
- **Source:** Dunnhumby retail dataset
- **Scale:** 2,912 items across multiple stores and categories
- **Granularity:** Daily and weekly sales data
- **Features:** Item ID, department, category, store, state, sell price, calendar events

---

### Forecasting Models

Five models were implemented and benchmarked:

| Model | RMSE | MAE | sMAPE (%) | Rank |
|-------|------|-----|-----------|------|
| XGBoost | 1.0743 | 0.4268 | 66.13 | 1st |
| LightGBM | 1.0894 | 0.5176 | 72.33 | 2nd |
| LSTM | 4.0438 | 1.0912 | 83.59 | 3rd |
| Prophet | 4.2500 | 1.5386 | 107.28 | 4th |
| ARIMA | 6.7461 | 2.0859 | 73.47 | 5th |

**Key finding:** XGBoost and LightGBM significantly outperform LSTM, Prophet, and ARIMA (Diebold-Mariano test, p < 0.001). No statistically significant difference was found between XGBoost and LightGBM (p = 0.281).

#### Statistical Validation
- **Diebold-Mariano test** — XGBoost vs all models
- **95% Confidence intervals** — bootstrapped RMSE per model
- **sMAPE** used instead of MAPE to handle near-zero demand items

---

### Inventory Optimization

Two inventory policies were implemented and compared:

#### EOQ (Economic Order Quantity)
- Applied to all **2,912 items**
- Computes optimal order quantity, reorder point, and safety stock
- Parameterized by holding cost rate (25%) and ordering cost ($50)

| Metric | Value |
|--------|-------|
| Items covered | 2,912 |
| Avg order quantity | 40.05 units |
| Avg reorder point | varies by item demand |

#### MILP (Linear Programming Optimization)
- Applied to **50 items** using SciPy HiGHS solver
- Minimizes total holding + ordering cost over full demand horizon
- All 50 items solved to **Optimal** status

| Metric | Value |
|--------|-------|
| Items solved | 50 |
| Avg total cost | 971.23 |
| Avg orders per item | 9.0 |
| Solver | SciPy HiGHS |

**Key finding:** MILP produces leaner replenishment schedules (avg 9 orders) compared to EOQ (avg order qty 40.05), reducing holding costs while meeting demand.

---

## Project Structure

```
supply_chain_project/
├── src/
│   ├── data_prep.py                  # Raw data loading and cleaning
│   ├── feature_engineering.py        # Feature creation for ML models
│   ├── weekly_data_prep.py           # Weekly aggregation pipeline
│   ├── weekly_feature_engineering.py # Weekly feature creation
│   ├── model_arima.py                # ARIMA forecasting model
│   ├── model_prophet.py              # Prophet forecasting model
│   ├── model_xgboost.py              # XGBoost forecasting model
│   ├── model_lightgbm.py             # LightGBM forecasting model
│   ├── model_lstm.py                 # LSTM forecasting model
│   ├── main_compare_models.py        # Model comparison runner
│   ├── aggregate_forecasts.py        # Forecast aggregation
│   ├── aggregate_weekly_results.py   # Weekly results aggregation
│   ├── forecast_generator.py         # Forecast output generator
│   ├── results_export.py             # Unified 5-model metrics export
│   ├── statistical_tests.py          # DM test + confidence intervals
│   ├── inventory_eoq.py              # EOQ policy computation
│   ├── inventory_milp.py             # LP-based inventory optimizer
│   ├── compare_inventory.py          # EOQ vs MILP comparison
│   ├── plot_forecast.py              # Forecast visualizations
│   ├── plot_weekly_forecast.py       # Weekly forecast plots
│   └── plot_model_comparison.py      # Model comparison plots
│
├── results/
│   ├── figs/                         # All generated plots
│   ├── model_scores/
│   │   ├── model_performance_final.csv   # 5-model benchmark table
│   │   ├── dm_test_results.csv           # Diebold-Mariano results
│   │   ├── wilcoxon_results.csv          # Wilcoxon test results
│   │   └── confidence_intervals.csv      # 95% CI per model
│   ├── inventory_eoq_policy.csv          # EOQ for 2912 items
│   ├── inventory_milp_policy.csv         # MILP for 50 items
│   └── forecast_output.csv              # Raw forecast data
│
└── data/                             # Raw Dunnhumby dataset
```

---

## Setup and Installation

```bash
# Clone the repository
git clone https://github.com/groot-ai-max/supply-chain-ml-optimization.git
cd supply-chain-ml-optimization

# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Running Phase 1

Run scripts in this exact order:

```bash
cd src

# Step 1 — Data pipeline
python data_prep.py
python feature_engineering.py
python weekly_data_prep.py
python weekly_feature_engineering.py

# Step 2 — Train all models
python model_arima.py
python model_prophet.py
python model_xgboost.py
python model_lightgbm.py
python model_lstm.py

# Step 3 — Compare and export results
python main_compare_models.py
python aggregate_forecasts.py
python aggregate_weekly_results.py
python results_export.py

# Step 4 — Statistical tests
python statistical_tests.py

# Step 5 — Inventory optimization
python inventory_eoq.py
python inventory_milp.py
python compare_inventory.py
```

---

## Requirements

```
pandas
numpy
scikit-learn
xgboost
lightgbm
tensorflow
prophet
statsmodels
scipy
matplotlib
seaborn
pulp
```

Install all:
```bash
pip install pandas numpy scikit-learn xgboost lightgbm tensorflow prophet statsmodels scipy matplotlib seaborn pulp
```

---

## Results Summary

### Forecasting
- XGBoost achieves best RMSE of **1.07** — 6x better than ARIMA (6.75)
- Tree-based models statistically dominate all classical methods (p < 0.001)
- XGBoost and LightGBM are statistically equivalent (p = 0.281)

### Inventory
- EOQ computed for all 2,912 items with avg order quantity of 40.05 units
- MILP optimizer achieved optimal solutions for all 50 evaluated items
- MILP produces leaner ordering schedules averaging 9 orders per item
- Cost distribution follows Pareto pattern — 68% of items under cost 500

---

## Roadmap

- [x] Phase 1 — Demand Forecasting + Inventory Optimization
- [ ] Phase 2 — Vehicle Routing Optimization (CVRPLIB, TSPLIB)
- [ ] Phase 3 — Production Scheduling (Taillard benchmark)
- [ ] Phase 4 — End-to-End RL Simulation (SC2)
- [ ] Phase 5 — Supplier Selection + Ranking

---

## Author
 Aklesh Mishra
