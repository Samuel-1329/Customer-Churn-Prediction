# 📊 Telecom Customer Churn Analysis

> **End-to-End Machine Learning Project** | Data Science Internship  
> Python · SQL · Scikit-learn · Power BI

---

## 🎯 Project Overview

A complete, industry-grade customer churn analysis for a telecom provider with **7,043 customers**. This project covers the full data science lifecycle: from raw data to ML models, explainability, customer segmentation, SQL analytics, and a Power BI business dashboard.

**Business Problem:** 23.1% of customers are churning, representing **$117,201/month** in lost revenue. Build a system to predict, understand, and prevent churn.

---

## 📁 Project Structure

```
telecom_churn_project/
│
├── data/
│   └── telecom_churn.csv              # Raw dataset (7,043 records)
│
├── src/
│   ├── generate_dataset.py            # Dataset generation script
│   ├── analysis_pipeline.py           # Complete ML pipeline (Phases 1–8)
│   └── generate_report.py             # Automated PDF report generator
│
├── sql/
│   ├── churn_analysis_queries.sql     # 20 SQL queries (setup + analysis)
│   └── run_sql_analysis.py            # SQLite execution script
│
├── outputs/
│   ├── csv/                           # 15+ CSV output files
│   │   ├── telecom_churn_cleaned.csv
│   │   ├── telecom_churn_featured.csv
│   │   ├── customer_segments_full.csv
│   │   ├── model_comparison.csv
│   │   ├── feature_importance.csv
│   │   └── bi_*.csv                   # Power BI ready datasets
│   ├── plots/                         # 12 analytical visualizations
│   │   ├── 01_churn_distribution.png
│   │   ├── 02_numerical_distributions.png
│   │   ├── 03_categorical_churn_rates.png
│   │   ├── 04_correlation_heatmap.png
│   │   ├── 05_boxplots.png
│   │   ├── 06_roc_curves.png
│   │   ├── 07_model_comparison.png
│   │   ├── 08_confusion_matrix.png
│   │   ├── 09_feature_importance.png
│   │   ├── 10_permutation_importance.png
│   │   ├── 11_customer_segmentation.png
│   │   └── 12_churn_prob_distribution.png
│   └── models/
│       ├── best_model_Logistic_Regression.pkl
│       └── scaler.pkl
│
├── reports/
│   └── Telecom_Churn_Analysis_Report.pdf   # Professional 2-page PDF
│
├── dashboard_guide/
│   └── PowerBI_Setup.md               # Step-by-step Power BI guide
│
└── README.md
```

---

## 🔄 Pipeline Phases

| Phase | Description | Key Output |
|-------|-------------|------------|
| 1 | Data Cleaning & EDA | `telecom_churn_cleaned.csv` |
| 2 | Exploratory Data Analysis | 5 EDA plots |
| 3 | Feature Engineering | 7 new features |
| 4 | SQL Analysis | 20 SQL queries |
| 5 | Model Training & Evaluation | 4 models, ROC curves |
| 6 | Explainable AI (XAI) | Feature & permutation importance |
| 7 | Customer Segmentation | 5-tier segment labels |
| 8 | Power BI Dashboard | 7 ready-to-import CSVs |

---

## 📈 Model Performance

| Model | Accuracy | F1 Score | ROC-AUC | CV AUC |
|-------|----------|----------|---------|--------|
| **Logistic Regression** | 0.6508 | 0.4949 | **0.7421** | 0.7494 |
| Gradient Boosting | 0.7622 | 0.2369 | 0.7370 | 0.7432 |
| Decision Tree | 0.5983 | 0.4779 | 0.7124 | 0.7068 |
| Random Forest | 0.7644 | 0.1981 | 0.7071 | 0.7241 |

> **Best Model:** Logistic Regression (highest ROC-AUC = 0.742)

---

## 👥 Customer Segments

| Segment | Count | Avg Churn Risk | Strategy |
|---------|-------|---------------|----------|
| 🔴 At Risk | 1,356 | 75% | Urgent retention campaign |
| 🟠 Dormant | 205 | 46% | Re-engagement offers |
| 🔵 New | 411 | 13% | Onboarding optimization |
| 🟡 Stable | 1,464 | 15% | Upsell/cross-sell |
| 🟢 Loyal | 3,607 | 7% | Loyalty rewards |

---

## 🔑 Key Business Insights

1. **Contract type is #1 churn driver** — Month-to-month: 35.4% churn vs Two-year: 6.65%
2. **$117,201/month revenue at risk** from predicted churners
3. **Fiber optic + month-to-month = 44% churn** — highest risk combination
4. **Electronic check payment** correlates with highest churn (26.9%)
5. **Early tenure is critical** — customers in months 0–12 churn at 29.4%

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/telecom-churn-analysis.git
cd telecom-churn-analysis

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn reportlab joblib

# 3. Generate dataset
python src/generate_dataset.py

# 4. Run full analysis pipeline
python src/analysis_pipeline.py

# 5. Run SQL analysis
python sql/run_sql_analysis.py

# 6. Generate PDF report
python src/generate_report.py
```

---

## 🛠️ Technologies

- **Python 3.12** — Core language
- **Pandas / NumPy** — Data manipulation
- **Scikit-learn** — ML models, evaluation, XAI
- **Matplotlib / Seaborn** — Visualizations
- **SQLite / SQL** — Database analytics
- **Power BI Desktop** — Business dashboard
- **ReportLab** — PDF report generation
- **Joblib** — Model persistence

---

## 📋 Interview FAQs

**Q: Why Logistic Regression performed best on ROC-AUC despite simpler architecture?**  
A: The churn signal in this dataset is largely linear — contract type and charge level are strong, interpretable predictors. LR with class balancing captures the probability calibration well. Tree-based models overfit to the majority class without SMOTE.

**Q: How did you handle class imbalance?**  
A: Used `class_weight='balanced'` in sklearn models, which inversely weights minority class samples. This improved recall for churners (the minority class), which is business-critical.

**Q: What does the customer segmentation enable?**  
A: Direct CRM integration. The At Risk segment (1,356 customers) gets immediate outreach; Loyal customers get loyalty programs; New customers get enhanced onboarding — all driven by ML scores rather than guesswork.

**Q: What would you improve with more time?**  
A: SHAP values for individual prediction explanations, SMOTE for oversampling, hyperparameter tuning with RandomizedSearchCV, and a FastAPI deployment for real-time scoring.

---

*Internship Project — Data Science & Machine Learning | June 2026*
