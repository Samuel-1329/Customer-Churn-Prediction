-- =============================================================================
-- TELECOM CUSTOMER CHURN ANALYSIS — SQL QUERIES
-- Author   : Data Science Intern
-- Project  : Customer Churn Analysis for Telecom Industry
-- Database : SQLite / PostgreSQL / MySQL compatible
-- =============================================================================
-- NOTE: Run these queries after importing telecom_churn_cleaned.csv as the
--       table 'telecom_churn'. Import customer_segments_full.csv as
--       'customer_segments'.
-- =============================================================================


-- ─────────────────────────────────────────────────────────────────────────────
-- SECTION 1: DATABASE SETUP (SQLite compatible)
-- ─────────────────────────────────────────────────────────────────────────────

-- Create main table
CREATE TABLE IF NOT EXISTS telecom_churn (
    customerID       TEXT PRIMARY KEY,
    gender           TEXT,
    SeniorCitizen    INTEGER,
    Partner          TEXT,
    Dependents       TEXT,
    tenure           INTEGER,
    PhoneService     TEXT,
    MultipleLines    TEXT,
    InternetService  TEXT,
    OnlineSecurity   TEXT,
    OnlineBackup     TEXT,
    DeviceProtection TEXT,
    TechSupport      TEXT,
    StreamingTV      TEXT,
    StreamingMovies  TEXT,
    Contract         TEXT,
    PaperlessBilling TEXT,
    PaymentMethod    TEXT,
    MonthlyCharges   REAL,
    TotalCharges     REAL,
    Churn            TEXT
);

-- Create segmentation table
CREATE TABLE IF NOT EXISTS customer_segments (
    customerID        TEXT PRIMARY KEY,
    tenure            INTEGER,
    MonthlyCharges    REAL,
    TotalCharges      REAL,
    Contract          TEXT,
    InternetService   TEXT,
    ChurnProbability  REAL,
    CustomerSegment   TEXT,
    Churn             TEXT
);


-- ─────────────────────────────────────────────────────────────────────────────
-- SECTION 2: BASIC EXPLORATORY QUERIES
-- ─────────────────────────────────────────────────────────────────────────────

-- Q1: Total customers and overall churn rate
SELECT
    COUNT(*)                                                AS TotalCustomers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)        AS TotalChurned,
    SUM(CASE WHEN Churn = 'No'  THEN 1 ELSE 0 END)        AS TotalRetained,
    ROUND(
        100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2
    )                                                       AS ChurnRate_Pct
FROM telecom_churn;


-- Q2: Churn rate by gender
SELECT
    gender,
    COUNT(*)                                                           AS Total,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)                   AS Churned,
    ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS ChurnRate_Pct
FROM telecom_churn
GROUP BY gender
ORDER BY ChurnRate_Pct DESC;


-- Q3: Churn rate by contract type
SELECT
    Contract,
    COUNT(*)                                                           AS Total,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)                   AS Churned,
    ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS ChurnRate_Pct,
    ROUND(AVG(MonthlyCharges), 2)                                     AS AvgMonthlyCharge,
    ROUND(AVG(tenure), 1)                                             AS AvgTenure_Months
FROM telecom_churn
GROUP BY Contract
ORDER BY ChurnRate_Pct DESC;


-- Q4: Churn rate by Internet Service type
SELECT
    InternetService,
    COUNT(*)                                                           AS Total,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)                   AS Churned,
    ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS ChurnRate_Pct,
    ROUND(AVG(MonthlyCharges), 2)                                     AS AvgMonthlyCharge
FROM telecom_churn
GROUP BY InternetService
ORDER BY ChurnRate_Pct DESC;


-- Q5: Churn rate by Payment Method
SELECT
    PaymentMethod,
    COUNT(*)                                                           AS Total,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)                   AS Churned,
    ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS ChurnRate_Pct
FROM telecom_churn
GROUP BY PaymentMethod
ORDER BY ChurnRate_Pct DESC;


-- ─────────────────────────────────────────────────────────────────────────────
-- SECTION 3: INTERMEDIATE ANALYSIS
-- ─────────────────────────────────────────────────────────────────────────────

-- Q6: Churn by Tenure Bands (CTE approach)
WITH TenureBands AS (
    SELECT *,
        CASE
            WHEN tenure BETWEEN 0  AND 12 THEN '0–12 Months'
            WHEN tenure BETWEEN 13 AND 24 THEN '13–24 Months'
            WHEN tenure BETWEEN 25 AND 48 THEN '25–48 Months'
            WHEN tenure BETWEEN 49 AND 72 THEN '49–72 Months'
            ELSE 'Unknown'
        END AS TenureBand
    FROM telecom_churn
)
SELECT
    TenureBand,
    COUNT(*)                                                           AS Total,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)                   AS Churned,
    ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS ChurnRate_Pct,
    ROUND(AVG(MonthlyCharges), 2)                                     AS AvgMonthlyCharge
FROM TenureBands
GROUP BY TenureBand
ORDER BY
    CASE TenureBand
        WHEN '0–12 Months'  THEN 1
        WHEN '13–24 Months' THEN 2
        WHEN '25–48 Months' THEN 3
        WHEN '49–72 Months' THEN 4
    END;


-- Q7: Senior citizen churn analysis
SELECT
    CASE SeniorCitizen WHEN 1 THEN 'Senior' ELSE 'Non-Senior' END AS CustomerType,
    COUNT(*)                                                        AS Total,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)                AS Churned,
    ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS ChurnRate_Pct,
    ROUND(AVG(MonthlyCharges), 2)                                   AS AvgMonthlyCharge
FROM telecom_churn
GROUP BY SeniorCitizen;


-- Q8: Revenue at risk from churned customers
SELECT
    ROUND(SUM(CASE WHEN Churn = 'Yes' THEN MonthlyCharges ELSE 0 END), 2) AS MonthlyRevenueAtRisk,
    ROUND(SUM(CASE WHEN Churn = 'Yes' THEN TotalCharges   ELSE 0 END), 2) AS TotalRevenueFromChurned,
    ROUND(AVG(CASE WHEN Churn = 'Yes' THEN MonthlyCharges END), 2)        AS AvgChargeChurned,
    ROUND(AVG(CASE WHEN Churn = 'No'  THEN MonthlyCharges END), 2)        AS AvgChargeRetained
FROM telecom_churn;


-- Q9: Multi-factor churn analysis (Contract + Internet)
SELECT
    Contract,
    InternetService,
    COUNT(*)                                                           AS Total,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)                   AS Churned,
    ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS ChurnRate_Pct
FROM telecom_churn
GROUP BY Contract, InternetService
ORDER BY ChurnRate_Pct DESC
LIMIT 10;


-- Q10: Customers without online security — churn breakdown
SELECT
    OnlineSecurity,
    COUNT(*)                                                           AS Total,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)                   AS Churned,
    ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS ChurnRate_Pct
FROM telecom_churn
GROUP BY OnlineSecurity
ORDER BY ChurnRate_Pct DESC;


-- ─────────────────────────────────────────────────────────────────────────────
-- SECTION 4: ADVANCED QUERIES
-- ─────────────────────────────────────────────────────────────────────────────

-- Q11: High-value customers at risk (top 20% spenders who churned)
WITH SpendPercentile AS (
    SELECT *,
        NTILE(5) OVER (ORDER BY MonthlyCharges DESC) AS SpendQuintile
    FROM telecom_churn
)
SELECT
    customerID,
    MonthlyCharges,
    TotalCharges,
    tenure,
    Contract,
    InternetService,
    Churn,
    SpendQuintile
FROM SpendPercentile
WHERE SpendQuintile = 1
  AND Churn = 'Yes'
ORDER BY MonthlyCharges DESC
LIMIT 20;


-- Q12: Customer Lifetime Value (CLV) estimation
SELECT
    customerID,
    tenure,
    MonthlyCharges,
    TotalCharges,
    Churn,
    ROUND(MonthlyCharges * 12 * 3, 2)                             AS EstimatedCLV_3yr,
    CASE
        WHEN MonthlyCharges > 85 THEN 'Premium'
        WHEN MonthlyCharges > 65 THEN 'High'
        WHEN MonthlyCharges > 45 THEN 'Medium'
        ELSE 'Low'
    END AS ValueTier
FROM telecom_churn
ORDER BY EstimatedCLV_3yr DESC
LIMIT 30;


-- Q13: Churn rate by number of services (using conditional aggregation)
WITH ServiceCount AS (
    SELECT *,
        (CASE WHEN PhoneService     = 'Yes' THEN 1 ELSE 0 END +
         CASE WHEN OnlineSecurity   = 'Yes' THEN 1 ELSE 0 END +
         CASE WHEN OnlineBackup     = 'Yes' THEN 1 ELSE 0 END +
         CASE WHEN DeviceProtection = 'Yes' THEN 1 ELSE 0 END +
         CASE WHEN TechSupport      = 'Yes' THEN 1 ELSE 0 END +
         CASE WHEN StreamingTV      = 'Yes' THEN 1 ELSE 0 END +
         CASE WHEN StreamingMovies  = 'Yes' THEN 1 ELSE 0 END) AS NumServices
    FROM telecom_churn
)
SELECT
    NumServices,
    COUNT(*)                                                           AS Total,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)                   AS Churned,
    ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS ChurnRate_Pct,
    ROUND(AVG(MonthlyCharges), 2)                                     AS AvgMonthlyCharge
FROM ServiceCount
GROUP BY NumServices
ORDER BY NumServices;


-- Q14: Month-over-month churn risk — customers in their first 6 months
SELECT
    tenure AS MonthsSinceJoining,
    COUNT(*)                                                           AS NewCustomers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)                   AS Churned,
    ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS ChurnRate_Pct
FROM telecom_churn
WHERE tenure <= 6
GROUP BY tenure
ORDER BY tenure;


-- Q15: Retention opportunity — at-risk customers with long tenure
SELECT
    cs.customerID,
    tc.tenure,
    tc.MonthlyCharges,
    tc.Contract,
    tc.InternetService,
    cs.ChurnProbability,
    cs.CustomerSegment
FROM customer_segments cs
JOIN telecom_churn tc ON cs.customerID = tc.customerID
WHERE cs.CustomerSegment = 'At Risk'
  AND tc.tenure >= 24
ORDER BY cs.ChurnProbability DESC, tc.MonthlyCharges DESC
LIMIT 25;


-- Q16: Segment performance summary
SELECT
    CustomerSegment,
    COUNT(*)                                                            AS TotalCustomers,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER(), 2)                  AS SegmentShare_Pct,
    ROUND(AVG(tenure), 1)                                               AS AvgTenure,
    ROUND(AVG(MonthlyCharges), 2)                                       AS AvgMonthlyCharge,
    ROUND(AVG(ChurnProbability), 3)                                     AS AvgChurnProb,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)                    AS ActualChurned
FROM customer_segments
GROUP BY CustomerSegment
ORDER BY AvgChurnProb DESC;


-- Q17: Payment method + contract combo risk matrix
SELECT
    tc.PaymentMethod,
    tc.Contract,
    COUNT(*)                                                            AS Total,
    ROUND(100.0 * SUM(CASE WHEN tc.Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS ChurnRate_Pct,
    ROUND(AVG(tc.MonthlyCharges), 2)                                   AS AvgCharge
FROM telecom_churn tc
GROUP BY tc.PaymentMethod, tc.Contract
ORDER BY ChurnRate_Pct DESC;


-- Q18: Churned customers' revenue loss summary
SELECT
    Contract,
    COUNT(*)                                                            AS ChurnedCount,
    ROUND(SUM(MonthlyCharges), 2)                                      AS MonthlyRevenueLost,
    ROUND(SUM(TotalCharges), 2)                                        AS TotalRevenueLost,
    ROUND(AVG(tenure), 1)                                              AS AvgTenureAtChurn
FROM telecom_churn
WHERE Churn = 'Yes'
GROUP BY Contract
ORDER BY MonthlyRevenueLost DESC;


-- ─────────────────────────────────────────────────────────────────────────────
-- SECTION 5: EXECUTIVE SUMMARY VIEW
-- ─────────────────────────────────────────────────────────────────────────────

-- Q19: Executive KPI Dashboard View
CREATE VIEW IF NOT EXISTS vw_executive_kpis AS
SELECT
    (SELECT COUNT(*) FROM telecom_churn)                                          AS TotalCustomers,
    (SELECT SUM(CASE WHEN Churn='Yes' THEN 1 ELSE 0 END) FROM telecom_churn)     AS TotalChurned,
    (SELECT ROUND(100.0*SUM(CASE WHEN Churn='Yes' THEN 1 ELSE 0 END)/COUNT(*),2)
     FROM telecom_churn)                                                           AS OverallChurnRate_Pct,
    (SELECT ROUND(SUM(CASE WHEN Churn='Yes' THEN MonthlyCharges ELSE 0 END),2)
     FROM telecom_churn)                                                           AS MonthlyRevAtRisk,
    (SELECT ROUND(AVG(tenure),1) FROM telecom_churn WHERE Churn='Yes')            AS AvgTenureAtChurn,
    (SELECT ROUND(AVG(MonthlyCharges),2) FROM telecom_churn WHERE Churn='Yes')    AS AvgChargeChurned,
    (SELECT COUNT(*) FROM customer_segments WHERE CustomerSegment='At Risk')      AS AtRiskCustomers,
    (SELECT COUNT(*) FROM customer_segments WHERE CustomerSegment='Loyal')        AS LoyalCustomers;


-- Q20: Final retention priority list (output for CRM)
SELECT
    cs.customerID,
    tc.gender,
    tc.SeniorCitizen,
    tc.tenure,
    tc.Contract,
    tc.InternetService,
    tc.PaymentMethod,
    tc.MonthlyCharges,
    cs.ChurnProbability,
    cs.CustomerSegment,
    CASE
        WHEN cs.ChurnProbability >= 0.75 THEN 'URGENT - Immediate Action'
        WHEN cs.ChurnProbability >= 0.55 THEN 'HIGH - Retention Campaign'
        WHEN cs.ChurnProbability >= 0.35 THEN 'MEDIUM - Monitor Closely'
        ELSE 'LOW - Regular Engagement'
    END AS RetentionPriority
FROM customer_segments cs
JOIN telecom_churn tc ON cs.customerID = tc.customerID
WHERE cs.CustomerSegment IN ('At Risk', 'Dormant')
ORDER BY cs.ChurnProbability DESC;
