# Power BI Dashboard Setup Guide
## Telecom Customer Churn Analysis

---

## Files to Import into Power BI

| CSV File | Table Name in Power BI |
|---|---|
| `telecom_churn_cleaned.csv` | `CustomerData` |
| `customer_segments_full.csv` | `CustomerSegments` |
| `bi_contract_churn.csv` | `ContractChurn` |
| `bi_payment_churn.csv` | `PaymentChurn` |
| `bi_internet_churn.csv` | `InternetChurn` |
| `bi_tenure_churn.csv` | `TenureChurn` |
| `model_comparison.csv` | `ModelPerformance` |

---

## Step 1: Load Data

1. Open Power BI Desktop
2. **Home → Get Data → Text/CSV**
3. Import all 7 CSV files listed above
4. In Power Query Editor, verify data types:
   - `ChurnProbability` → Decimal Number
   - `tenure`, `MonthlyCharges`, `TotalCharges` → Decimal/Whole Number
   - `Churn`, `Contract`, `CustomerSegment` → Text

---

## Step 2: Data Model Relationships

Create these relationships (Home → Manage Relationships):

- `CustomerData[customerID]` → `CustomerSegments[customerID]` (1:1, active)

---

## Step 3: DAX Measures

In Power BI, create these measures:

```dax
-- Overall churn rate
Churn Rate = 
DIVIDE(
    COUNTROWS(FILTER(CustomerData, CustomerData[Churn] = "Yes")),
    COUNTROWS(CustomerData),
    0
)

-- Monthly revenue at risk
Monthly Revenue At Risk = 
SUMX(FILTER(CustomerData, CustomerData[Churn] = "Yes"), CustomerData[MonthlyCharges])

-- Avg monthly charge (churned)
Avg Charge Churned = 
AVERAGEX(FILTER(CustomerData, CustomerData[Churn] = "Yes"), CustomerData[MonthlyCharges])

-- At risk count
At Risk Count = 
COUNTROWS(FILTER(CustomerSegments, CustomerSegments[CustomerSegment] = "At Risk"))

-- Loyal customer count
Loyal Count = 
COUNTROWS(FILTER(CustomerSegments, CustomerSegments[CustomerSegment] = "Loyal"))
```

---

## Step 4: Dashboard Pages & Visuals

### Page 1 — Executive Overview
| Visual | Type | Fields |
|---|---|---|
| Total Customers | Card | COUNT(customerID) |
| Churn Rate | Card | [Churn Rate] measure |
| Monthly Revenue at Risk | Card | [Monthly Revenue At Risk] |
| At-Risk Customers | Card | [At Risk Count] |
| Churn Distribution | Donut Chart | Churn → Legend, customerID → Values |
| Churn by Contract | Bar Chart | Contract → Axis, ChurnRate_Pct → Value (from ContractChurn) |
| Churn by Internet Service | Bar Chart | InternetService → Axis, ChurnRate_Pct → Value |

### Page 2 — Churn Drivers Analysis
| Visual | Type | Fields |
|---|---|---|
| Churn by Payment Method | Horizontal Bar | PaymentMethod, ChurnRate_Pct |
| Churn by Tenure Band | Line Chart | TenureBand → Axis, ChurnRate_Pct → Value |
| Monthly Charges vs Churn | Box Plot / Scatter | MonthlyCharges, Churn |
| Contract × Internet Matrix | Matrix Visual | Contract → Rows, InternetService → Columns, ChurnRate_Pct |

### Page 3 — Customer Segmentation
| Visual | Type | Fields |
|---|---|---|
| Segment Distribution | Treemap | CustomerSegment → Category, Count → Values |
| Avg Churn Prob by Segment | Bar Chart | CustomerSegment, AvgChurnProb |
| Segment KPIs | Multi-row Card | Segment, Count, AvgChurnProb |
| Customer Drill-through Table | Table | customerID, tenure, MonthlyCharges, Contract, ChurnProbability, CustomerSegment |

### Page 4 — Model Performance
| Visual | Type | Fields |
|---|---|---|
| Model Comparison | Clustered Bar | Model → Axis, Accuracy/F1/ROC_AUC → Values |
| Feature Importance | Bar Chart | Feature, Importance (from feature_importance.csv) |

---

## Step 5: Formatting Tips

- **Theme**: Use "Innovation" or custom blue theme (hex: #1565C0)
- **Conditional formatting** on ChurnRate: Red (>30%), Yellow (15–30%), Green (<15%)
- **Segment colors**: At Risk = Red (#F44336), Loyal = Green (#4CAF50), Dormant = Grey
- Add **slicers** for: Contract, InternetService, Gender, SeniorCitizen
- Set **page background** to light grey (#F5F5F5) for professional look

---

## Step 6: Publish & Share

1. **File → Publish → Publish to Power BI**
2. Select your workspace
3. Share the dashboard link with stakeholders
4. Schedule data refresh if connected to live data

---

## Interview Talking Points

> *"I built a 4-page Power BI dashboard connected to 7 CSV outputs from my Python ML pipeline. The executive overview shows KPI cards for churn rate, revenue at risk, and at-risk customer count. The segmentation page lets business users drill down to individual customers flagged for retention campaigns, with churn probability scores from our Random Forest model."*
