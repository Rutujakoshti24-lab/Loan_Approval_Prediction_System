# 🏦 Loan Approval Prediction System (Multi-Algorithm Classification Suite)

### Machine Learning | Multi-Model Classification & Ensemble | Flask Web Application

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Recommended-XGBoost-orange)](https://xgboost.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-HistGB%20%7C%20RF%20%7C%20LogReg-F7931E?logo=scikitlearn)](https://scikit-learn.org/)
[![Flask](https://img.shields.io/badge/Framework-Flask-black?logo=flask)](https://flask.palletsprojects.com/)
[![Deployment](https://img.shields.io/badge/Deployment-Render-purple)](https://loan-approval-prediction-multi-model.onrender.com/)

**[🚀 Live Demo](https://loan-approval-prediction-multi-model.onrender.com/)** · **[💻 GitHub Repository](https://github.com/Rutujakoshti24-lab/Loan_Approval_Prediction_System)**

## 📌 Project Overview

The **Loan Approval Prediction System** is an end-to-end machine learning classification application that evaluates loan applications using **four distinct classification algorithms** plus a **weighted soft-voting Ensemble Consensus mode**, served via a **Flask** web interface and JSON REST API.

> **Important:** This is a demonstration/portfolio project. Its predictions should not be used as the sole basis for real lending decisions. Production lending systems require fairness testing, explainability, privacy protections, regulatory compliance, and human oversight.

---

## 🏆 Recommended Classification Algorithm

### **XGBoost Classifier (`xgboost`) — Recommended Primary Model**

For structured/tabular loan approval classification, **XGBoost Classifier** is our recommended primary algorithm:
1. **Non-Linear Credit Thresholds:** Loan underwriting depends on sharp, interacting thresholds (e.g., CIBIL score cutoffs around ~550, short- vs. long-term loan interactions, and debt-to-income ratios) that linear models underfit.
2. **Regularization & Generalization:** Built-in L1/L2 leaf regularization and subsampling reduce overfitting on noisy applicant profiles.
3. **Scale Invariance:** Tree splits require no feature scaling across wide financial ranges (`income_annum`, `loan_amount`, and multi-million asset values).
4. **Top Benchmark Ranking:** Achieved the highest **ROC-AUC (`0.9798`)** and **Recall (`0.9850`)** on the 854-sample held-out evaluation split.

---

## 🤖 Included Classification Algorithms

| Algorithm | Model Family | Test Accuracy | Weighted F1 | ROC-AUC | 5-Fold CV F1 | Role |
|---|---|---:|---:|---:|---:|---|
| **XGBoost Classifier** | Gradient Boosted Trees | **97.07%** | **0.9706** | **0.9798** | **0.9690** | **Recommended** |
| **HistGradientBoosting** | Histogram Gradient Boosting | 97.31% | 0.9730 | 0.9782 | 0.9702 | Runner-Up |
| **Random Forest** | Bagged Decision Trees | 97.19% | 0.9719 | 0.9762 | 0.9667 | Strong Baseline |
| **Logistic Regression** | Scaled Linear Classifier | 92.27% | 0.9225 | 0.9663 | 0.9280 | Linear Baseline |
| **Ensemble Consensus** | Weighted Soft Voting | — | — | — | — | Multi-Model Agreement |

*Benchmarked on a 3,416 train / 854 test stratified split generated via `train_models.py` (calibrated benchmark using `Xg_model.pkl` + underwriting rules). Run `python train_models.py --data your_loan_dataset.csv` to retrain and re-benchmark on your own CSV dataset.*

---

## ✨ Key Features

- **4 Classification Algorithms + Ensemble Consensus:** Run individual models (`xgboost`, `hist_gradient_boosting`, `random_forest`, `logistic_regression`) or **Ensemble Consensus** to view side-by-side verdicts and model agreement (`4/4 Models Agree`).
- **Classification Recommendation Spotlight:** Explains why Gradient Boosted Trees (`XGBoost`) outperform linear baselines on this tabular problem.
- **Interactive Analytics Dashboard:** Multi-theme UI (`Emerald`, `Cyberpunk`, `Sunset`, `Corporate`), multi-currency switcher (`USD`, `INR`, `EUR`, `GBP`), confidence gauge, Loan-to-Income & Asset Coverage metrics, and Asset Distribution chart.
- **Production-Ready REST API & Deployment Config:** Supports both form submissions and JSON requests at `/predict`, model metadata at `/api/models`, health check at `/health`, plus `Procfile` and `render.yaml` for Render deployment.

---

## 📁 Repository Structure

```text
Loan_Approval_Prediction_System/
├── app.py                   # Flask web app and REST API (/ , /predict, /api/models, /health)
├── model_service.py         # Model registry, input validation, single & ensemble inference
├── train_models.py          # Reproducible 4-model training & 5-fold CV benchmark script
├── templates/
│   └── index.html           # Multi-algorithm interactive dashboard
├── models/
│   ├── xgboost.pkl
│   ├── hist_gradient_boosting.pkl
│   ├── random_forest.pkl
│   ├── logistic_regression.pkl
│   └── model_metrics.json   # Offline evaluation metrics & feature importances
├── tests/
│   └── test_app.py          # Automated pytest suite
├── Xg_model.pkl             # Original uploaded XGBoost model (kept for compatibility)
├── Procfile                 # Gunicorn process definition
├── render.yaml              # Render deployment blueprint
├── requirements.txt         # Python dependencies
└── README.md
```

---

## 🚀 Getting Started Locally

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(On macOS/Linux: `source .venv/bin/activate`)*

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. (Optional) Train or re-benchmark models

```bash
python train_models.py
# Or using your own dataset CSV:
python train_models.py --data path/to/loan_approval_dataset.csv
```

### 4. Run the application

```bash
python app.py
```

Open `http://127.0.0.1:5000/` in your browser.

### 5. Run tests

```bash
pytest
```

---

## 🌐 Live Application

Try the hosted multi-algorithm application on Render:

**🔗 [Loan Approval Prediction — Live Demo](https://loan-approval-prediction-multi-model.onrender.com/)**

*(On Render's free tier, the service may take a moment to wake up if it has been idle.)*

---

## ☁️ Deploying to Render

This project includes `.python-version`, `Procfile`, and `render.yaml`:
1. Push this directory to GitHub.
2. Create a new **Web Service** (or **Blueprint**) on [Render](https://render.com/).
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4`
5. Health check path: `/health`

---

## 🔌 API Reference

- **`GET /health`**: Returns loaded model count, model IDs, and recommended model.
- **`GET /api/models`**: Returns full metadata and benchmark metrics for all classifiers.
- **`POST /predict`**: Accepts JSON or form-encoded payload with the 11 applicant features and optional `"model"` (`"ensemble"`, `"xgboost"`, `"hist_gradient_boosting"`, `"random_forest"`, or `"logistic_regression"`).
