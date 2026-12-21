# Transaction Fraud & Anomaly Detection

A complete, leak-free data mining project that flags suspicious card/digital payments while keeping **false blocks on legitimate customers low** — combining **unsupervised anomaly detection** (`Isolation Forest`, `Local Outlier Factor`), **supervised & hybrid Gradient Boosting**, **chronological time-based evaluation**, **precision-recall & cost-sensitive threshold tuning**, and a **calibrated 3-tier decision table (`APPROVE` / `REVIEW` / `BLOCK`)** with an interactive Flask web dashboard.

> **Dataset note:** Data is synthetically generated (`src/generate_data.py`) to emulate 90 days of realistic payment traffic across 1,200 customers (42,207 transactions, 2.15% fraud rate) with legitimate hard negatives (travel, multi-device usage, holiday shopping peaks) and an emerging structuring fraud surge (concept drift) in the final test window. You can swap in a real CSV (e.g., Kaggle Credit Card Fraud or IEEE-CIS) by mapping the input columns consumed by `src/features.py`.

## Key Results (Unseen Future Test Set: 8,442 txns, 159 fraud)

| Model | PR-AUC | ROC-AUC | Recall @ 0.5% FPR | Recall @ 1.0% FPR |
|---|---:|---:|---:|---:|
| LOF (Unsupervised, 11 continuous features) | 0.1392 | 0.7216 | 15.1% | 18.9% |
| Isolation Forest (Unsupervised) | 0.5598 | 0.9299 | 49.7% | 55.3% |
| Classic GBDT (`GradientBoostingClassifier`) | 0.8205 | 0.9880 | 76.1% | 80.5% |
| HistGBDT (Base behavioral features) | 0.8642 | 0.9916 | 81.8% | 86.2% |
| **Hybrid HistGBDT + IF + LOF** | **0.8770** | **0.9934** | **83.6%** | **85.5%** |

### Calibrated 3-Tier Decision Table (`APPROVE` / `REVIEW` / `BLOCK`)

| Decision | Calibrated Probability | Risk Score (0–1000) | Action | Test Legit Volume | Test Fraud Volume |
|---|---|---|---|---|---|
| **APPROVE** | `< 0.030` | `0 – 29` | Instant approval, zero friction | **7,855 (94.83%)** | 8 (5.0% missed) |
| **REVIEW** | `0.030 – 0.480` | `30 – 479` | Step-up 3DS / OTP or analyst check (\$6) | 398 (4.81%) | **21 (13.2%)** |
| **BLOCK** | `≥ 0.480` | `480 – 1000` | Auto-decline & immediate alert (\$35 FP cost) | **30 (0.36%)** | **130 (81.8%)** |

- **Total fraud blocked or sent to review:** **94.97%** (151 / 159)
- **Legitimate auto-block rate:** **0.36%** (30 / 8,283)
- **Expected test-set business cost:** **\$6,351.50** vs Naive 0.50 Block-Only **\$8,265.00** (**23.2% reduction**)

## Project Structure

```text
mubashra/
├── data/
│   ├── transactions_raw.csv            # Chronological raw transactions (42,207 rows)
│   └── transactions_scored_test.csv    # Future test set with scores & decisions
├── figures/                            # 8 publication-grade analysis plots (PNG)
├── models/
│   ├── fraud_pipeline.joblib           # Saved scaler, IF, LOF, Hybrid GBDT, calibrator & thresholds
│   └── summary_metrics.json            # Full evaluation metrics & decision table stats
├── notebooks/
│   └── Fraud_Anomaly_Detection.ipynb   # Executed step-by-step walkthrough notebook
├── src/
│   ├── generate_data.py                # Reproducible synthetic payment generator (with drift)
│   ├── features.py                     # Strictly causal, leak-free feature engineering
│   ├── train_evaluate.py               # Time-based split, modeling, calibration, plots & table
│   └── app.py                          # Interactive Flask dashboard & live risk-scoring API
├── templates/index.html                # Dashboard web UI
├── static/style.css                    # Dashboard styling
├── REPORT.md                           # Complete academic project report
└── requirements.txt
```

## Quick Start

```bash
# 1. Install dependencies (Python 3.12 recommended)
pip install -r requirements.txt

# 2. Run the full data generation -> training -> calibration -> plots pipeline
python -m src.train_evaluate

# 3. Launch the interactive dashboard & live risk scorer
python -m src.app
# Open http://127.0.0.1:5050 in your browser
```

## Interactive Dashboard Features

- Live KPI cards & calibrated **Approve / Review / Block** decision table
- **Live Transaction Risk Scorer** with one-click presets (`Normal Grocery`, `Legit Traveler`, `Card-Testing Burst`, `Foreign ATO Wire`, `Drifted Crypto Structuring`)
- Model comparison table & filterable **Future Test Transaction Explorer**
- Embedded gallery of all 8 analytical figures (`figures/01_*.png` – `08_*.png`)
