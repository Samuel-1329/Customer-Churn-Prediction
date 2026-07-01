"""
=============================================================================
TELECOM CUSTOMER CHURN ANALYSIS - COMPLETE ML PIPELINE
=============================================================================
Author      : Data Science Intern
Project     : Customer Churn Analysis for Telecom Industry
Tools       : Python, Pandas, Scikit-learn, Matplotlib, Seaborn
Dataset     : Simulated IBM-style Telecom Churn Dataset (7043 records)
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, precision_recall_curve,
                             f1_score, accuracy_score)
from sklearn.inspection import permutation_importance
import joblib
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
DATA_PATH    = '/home/claude/telecom_churn_project/data/telecom_churn.csv'
OUT_CSV      = '/home/claude/telecom_churn_project/outputs/csv'
OUT_PLOTS    = '/home/claude/telecom_churn_project/outputs/plots'
OUT_MODELS   = '/home/claude/telecom_churn_project/outputs/models'

PALETTE = {'No': '#2196F3', 'Yes': '#F44336'}
sns.set_theme(style='whitegrid', palette='muted', font_scale=1.1)

# ═══════════════════════════════════════════════════════════════════════════
# PHASE 1 – DATA LOADING & CLEANING
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  PHASE 1: DATA LOADING & CLEANING")
print("="*60)

df = pd.read_csv(DATA_PATH)
print(f"Shape: {df.shape}")
print(f"\nColumn dtypes:\n{df.dtypes}")
print(f"\nMissing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
print(f"\nDuplicate rows: {df.duplicated().sum()}")

# Fix TotalCharges: should be numeric
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Impute missing TotalCharges with median
median_tc = df['TotalCharges'].median()
df['TotalCharges'] = df['TotalCharges'].fillna(median_tc)
print(f"\nTotalCharges missing after imputation: {df['TotalCharges'].isna().sum()}")

# Save cleaned dataset
df.to_csv(f'{OUT_CSV}/telecom_churn_cleaned.csv', index=False)
print(f"\nCleaned dataset saved → outputs/csv/telecom_churn_cleaned.csv")

# ═══════════════════════════════════════════════════════════════════════════
# PHASE 2 – EXPLORATORY DATA ANALYSIS (EDA)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  PHASE 2: EXPLORATORY DATA ANALYSIS")
print("="*60)

print(f"\nChurn distribution:\n{df['Churn'].value_counts()}")
print(f"\nChurn rate: {df['Churn'].value_counts(normalize=True)['Yes']*100:.1f}%")
print(f"\nDescriptive stats:\n{df[['tenure','MonthlyCharges','TotalCharges']].describe().round(2)}")

# --- Plot 1: Churn Distribution ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Customer Churn Distribution', fontsize=15, fontweight='bold')

churn_counts = df['Churn'].value_counts()
axes[0].pie(churn_counts, labels=['Retained', 'Churned'],
            colors=['#2196F3', '#F44336'], autopct='%1.1f%%',
            startangle=90, explode=(0, 0.05),
            textprops={'fontsize': 12})
axes[0].set_title('Churn Proportion')

sns.countplot(data=df, x='Churn', palette=PALETTE, ax=axes[1])
axes[1].set_title('Churn Count')
axes[1].set_xlabel('Churn')
axes[1].set_ylabel('Number of Customers')
for p in axes[1].patches:
    axes[1].annotate(f'{int(p.get_height()):,}', (p.get_x() + p.get_width()/2, p.get_height()),
                    ha='center', va='bottom', fontsize=11)
plt.tight_layout()
plt.savefig(f'{OUT_PLOTS}/01_churn_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("Plot 1 saved: churn_distribution")

# --- Plot 2: Numerical Feature Distributions ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Numerical Features vs Churn', fontsize=14, fontweight='bold')
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
for ax, col in zip(axes, num_cols):
    for churn_val, color in PALETTE.items():
        subset = df[df['Churn'] == churn_val][col]
        ax.hist(subset, bins=30, alpha=0.6, color=color, label=f'Churn={churn_val}', density=True)
    ax.set_title(col)
    ax.set_xlabel(col)
    ax.set_ylabel('Density')
    ax.legend()
plt.tight_layout()
plt.savefig(f'{OUT_PLOTS}/02_numerical_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("Plot 2 saved: numerical_distributions")

# --- Plot 3: Categorical Features ---
cat_cols = ['Contract', 'PaymentMethod', 'InternetService', 'gender']
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle('Categorical Features vs Churn Rate', fontsize=14, fontweight='bold')
axes = axes.flatten()
for ax, col in zip(axes, cat_cols):
    ct = df.groupby(col)['Churn'].apply(lambda x: (x == 'Yes').mean() * 100).reset_index()
    ct.columns = [col, 'ChurnRate']
    ct = ct.sort_values('ChurnRate', ascending=False)
    bars = ax.bar(ct[col], ct['ChurnRate'],
                  color=plt.cm.RdYlGn_r(ct['ChurnRate'].values / ct['ChurnRate'].max()))
    ax.set_title(f'Churn Rate by {col}')
    ax.set_xlabel(col)
    ax.set_ylabel('Churn Rate (%)')
    ax.tick_params(axis='x', rotation=20)
    for bar, val in zip(bars, ct['ChurnRate']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}%', ha='center', fontsize=9)
plt.tight_layout()
plt.savefig(f'{OUT_PLOTS}/03_categorical_churn_rates.png', dpi=150, bbox_inches='tight')
plt.close()
print("Plot 3 saved: categorical_churn_rates")

# --- Plot 4: Correlation Heatmap ---
df_enc = df.copy()
le = LabelEncoder()
cat_features = df_enc.select_dtypes(include='object').columns.tolist()
cat_features.remove('customerID')
for col in cat_features:
    df_enc[col] = le.fit_transform(df_enc[col])

corr = df_enc.drop(columns=['customerID']).corr()
fig, ax = plt.subplots(figsize=(16, 12))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, linewidths=0.5, ax=ax, annot_kws={'size': 7})
ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT_PLOTS}/04_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("Plot 4 saved: correlation_heatmap")

# --- Plot 5: Box plots ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Box Plots: Numerical Features by Churn', fontsize=14, fontweight='bold')
for ax, col in zip(axes, num_cols):
    sns.boxplot(data=df, x='Churn', y=col, palette=PALETTE, ax=ax)
    ax.set_title(col)
plt.tight_layout()
plt.savefig(f'{OUT_PLOTS}/05_boxplots.png', dpi=150, bbox_inches='tight')
plt.close()
print("Plot 5 saved: boxplots")

# ═══════════════════════════════════════════════════════════════════════════
# PHASE 3 – FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  PHASE 3: FEATURE ENGINEERING")
print("="*60)

df_fe = df.copy()

# 1. Tenure bands
df_fe['TenureBand'] = pd.cut(df_fe['tenure'],
    bins=[-1, 12, 24, 48, 72], labels=['0-12m', '13-24m', '25-48m', '49-72m'])

# 2. Revenue tier
df_fe['RevenueTier'] = pd.cut(df_fe['MonthlyCharges'],
    bins=[0, 35, 65, 85, 200], labels=['Low', 'Medium', 'High', 'Premium'])

# 3. Number of services subscribed
service_cols = ['PhoneService', 'OnlineSecurity', 'OnlineBackup',
                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
df_fe['NumServices'] = sum(
    (df_fe[c].isin(['Yes'])).astype(int) for c in service_cols)

# 4. Has internet flag
df_fe['HasInternet'] = (df_fe['InternetService'] != 'No').astype(int)

# 5. Average charge per month (handles tenure=0)
df_fe['AvgMonthlyCharge'] = np.where(
    df_fe['tenure'] > 0, df_fe['TotalCharges'] / df_fe['tenure'], df_fe['MonthlyCharges'])

# 6. Is auto-pay
df_fe['IsAutoPay'] = df_fe['PaymentMethod'].isin(
    ['Bank transfer (automatic)', 'Credit card (automatic)']).astype(int)

# 7. Long-term customer flag
df_fe['IsLongTerm'] = (df_fe['tenure'] >= 24).astype(int)

print("New features created:")
new_features = ['TenureBand', 'RevenueTier', 'NumServices', 'HasInternet',
                'AvgMonthlyCharge', 'IsAutoPay', 'IsLongTerm']
for f in new_features:
    print(f"  → {f}: {df_fe[f].nunique()} unique values")

df_fe.to_csv(f'{OUT_CSV}/telecom_churn_featured.csv', index=False)
print("\nFeature-engineered dataset saved.")

# ═══════════════════════════════════════════════════════════════════════════
# PHASE 4 – MODEL PREPARATION
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  PHASE 4: MODEL PREPARATION")
print("="*60)

df_model = df_fe.copy()
df_model.drop(columns=['customerID', 'TenureBand', 'RevenueTier'], inplace=True)

# Encode categorical
le_map = {}
for col in df_model.select_dtypes(include='object').columns:
    if col != 'Churn':
        le_map[col] = LabelEncoder()
        df_model[col] = le_map[col].fit_transform(df_model[col])

# Target
df_model['Churn'] = (df_model['Churn'] == 'Yes').astype(int)

X = df_model.drop(columns=['Churn'])
y = df_model['Churn']

# Impute any remaining NaNs
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy='median')
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

print(f"Features: {X.shape[1]}, Samples: {X.shape[0]}")
print(f"Class balance: {y.value_counts().to_dict()}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

# ═══════════════════════════════════════════════════════════════════════════
# PHASE 5 – MODEL TRAINING & EVALUATION
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  PHASE 5: MODEL TRAINING & EVALUATION")
print("="*60)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
    'Decision Tree':       DecisionTreeClassifier(max_depth=6, random_state=42, class_weight='balanced'),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=100, random_state=42),
}

results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    X_tr = X_train_sc if name == 'Logistic Regression' else X_train
    X_te = X_test_sc  if name == 'Logistic Regression' else X_test

    model.fit(X_tr, y_train)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]

    cv_scores = cross_val_score(model, X_tr, y_train, cv=cv, scoring='roc_auc')

    results[name] = {
        'model': model,
        'y_pred': y_pred,
        'y_prob': y_prob,
        'accuracy': accuracy_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_prob),
        'cv_auc': cv_scores.mean(),
        'cv_std': cv_scores.std()
    }
    print(f"\n{name}:")
    print(f"  Accuracy : {results[name]['accuracy']:.4f}")
    print(f"  F1 Score : {results[name]['f1']:.4f}")
    print(f"  ROC-AUC  : {results[name]['roc_auc']:.4f}")
    print(f"  CV AUC   : {results[name]['cv_auc']:.4f} ± {results[name]['cv_std']:.4f}")
    print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))

# Model comparison CSV
comp_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Accuracy': [r['accuracy'] for r in results.values()],
    'F1_Score': [r['f1'] for r in results.values()],
    'ROC_AUC': [r['roc_auc'] for r in results.values()],
    'CV_AUC': [r['cv_auc'] for r in results.values()],
    'CV_Std': [r['cv_std'] for r in results.values()],
}).round(4)
comp_df.to_csv(f'{OUT_CSV}/model_comparison.csv', index=False)
print(f"\nModel comparison saved.")

# --- Plot 6: ROC Curves ---
fig, ax = plt.subplots(figsize=(8, 6))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
for (name, res), color in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    ax.plot(fpr, tpr, label=f"{name} (AUC={res['roc_auc']:.3f})", color=color, lw=2)
ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random Classifier')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves – All Models', fontsize=13, fontweight='bold')
ax.legend(loc='lower right')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{OUT_PLOTS}/06_roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("Plot 6 saved: roc_curves")

# --- Plot 7: Model Comparison Bar ---
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Model Performance Comparison', fontsize=14, fontweight='bold')
metrics = ['Accuracy', 'F1_Score', 'ROC_AUC']
bar_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
for ax, metric in zip(axes, metrics):
    bars = ax.bar(comp_df['Model'], comp_df[metric], color=bar_colors, alpha=0.85)
    ax.set_title(metric.replace('_', ' '))
    ax.set_ylim(0.5, 1.0)
    ax.tick_params(axis='x', rotation=15)
    for bar, val in zip(bars, comp_df[metric]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                f'{val:.3f}', ha='center', fontsize=9)
plt.tight_layout()
plt.savefig(f'{OUT_PLOTS}/07_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("Plot 7 saved: model_comparison")

# Best model = highest ROC-AUC
best_name = comp_df.loc[comp_df['ROC_AUC'].idxmax(), 'Model']
best = results[best_name]
print(f"\nBest Model: {best_name} (ROC-AUC={best['roc_auc']:.4f})")

# --- Plot 8: Confusion Matrix (Best Model) ---
cm = confusion_matrix(y_test, best['y_pred'])
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['No Churn', 'Churn'],
            yticklabels=['No Churn', 'Churn'])
ax.set_title(f'Confusion Matrix – {best_name}', fontsize=13, fontweight='bold')
ax.set_ylabel('Actual')
ax.set_xlabel('Predicted')
plt.tight_layout()
plt.savefig(f'{OUT_PLOTS}/08_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print("Plot 8 saved: confusion_matrix")

# Save best model
joblib.dump(best['model'], f'{OUT_MODELS}/best_model_{best_name.replace(" ", "_")}.pkl')
joblib.dump(scaler, f'{OUT_MODELS}/scaler.pkl')
print(f"Best model saved: {best_name}")

# ═══════════════════════════════════════════════════════════════════════════
# PHASE 6 – FEATURE IMPORTANCE / EXPLAINABLE AI
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  PHASE 6: FEATURE IMPORTANCE (XAI)")
print("="*60)

# Use Random Forest for feature importance
rf_model = results['Random Forest']['model']
feat_imp = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

feat_imp.to_csv(f'{OUT_CSV}/feature_importance.csv', index=False)
print(f"\nTop 10 Features:\n{feat_imp.head(10).to_string(index=False)}")

# --- Plot 9: Feature Importance ---
fig, ax = plt.subplots(figsize=(10, 8))
top15 = feat_imp.head(15)
colors_fi = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(top15)))[::-1]
bars = ax.barh(top15['Feature'][::-1], top15['Importance'][::-1], color=colors_fi)
ax.set_title('Top 15 Feature Importances (Random Forest)', fontsize=13, fontweight='bold')
ax.set_xlabel('Importance Score')
for bar, val in zip(bars, top15['Importance'][::-1]):
    ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
            f'{val:.4f}', va='center', fontsize=9)
plt.tight_layout()
plt.savefig(f'{OUT_PLOTS}/09_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("Plot 9 saved: feature_importance")

# Permutation importance on test set
perm_imp = permutation_importance(rf_model, X_test, y_test, n_repeats=10, random_state=42)
perm_df = pd.DataFrame({
    'Feature': X.columns,
    'MeanDecrease': perm_imp.importances_mean,
    'Std': perm_imp.importances_std
}).sort_values('MeanDecrease', ascending=False)

# --- Plot 10: Permutation Importance ---
fig, ax = plt.subplots(figsize=(10, 8))
top12 = perm_df.head(12)
ax.barh(top12['Feature'][::-1], top12['MeanDecrease'][::-1],
        xerr=top12['Std'][::-1], color='steelblue', alpha=0.8, capsize=4)
ax.set_title('Permutation Importance (Test Set)', fontsize=13, fontweight='bold')
ax.set_xlabel('Mean Accuracy Decrease')
plt.tight_layout()
plt.savefig(f'{OUT_PLOTS}/10_permutation_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("Plot 10 saved: permutation_importance")

# ═══════════════════════════════════════════════════════════════════════════
# PHASE 7 – CUSTOMER SEGMENTATION
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  PHASE 7: CUSTOMER SEGMENTATION")
print("="*60)

# Get churn probabilities for full dataset
df_seg = df_fe.copy()
df_seg_model = df_model.copy() if 'Churn' in df_model.columns else None

# Re-encode full dataset for prediction
df_full = df_fe.copy()
df_full.drop(columns=['customerID', 'TenureBand', 'RevenueTier', 'Churn'], inplace=True)
for col in df_full.select_dtypes(include='object').columns:
    df_full[col] = le_map[col].transform(df_full[col])

X_full = df_full[X.columns]
churn_probs = rf_model.predict_proba(X_full)[:, 1]
df_fe['ChurnProbability'] = churn_probs

# Segmentation rules
def segment_customer(row):
    prob = row['ChurnProbability']
    tenure = row['tenure']
    if prob >= 0.55:
        return 'At Risk'
    elif prob < 0.25 and tenure >= 24:
        return 'Loyal'
    elif tenure < 6 and prob < 0.40:
        return 'New'
    elif tenure >= 6 and prob < 0.40:
        return 'Stable'
    else:
        return 'Dormant'

df_fe['CustomerSegment'] = df_fe.apply(segment_customer, axis=1)

seg_summary = df_fe.groupby('CustomerSegment').agg(
    Count=('customerID', 'count'),
    AvgTenure=('tenure', 'mean'),
    AvgMonthlyCharge=('MonthlyCharges', 'mean'),
    AvgChurnProb=('ChurnProbability', 'mean'),
    ChurnRate=('Churn', lambda x: (x == 'Yes').mean() * 100)
).round(2).reset_index()

print(f"\nCustomer Segments:\n{seg_summary.to_string(index=False)}")
seg_summary.to_csv(f'{OUT_CSV}/customer_segments_summary.csv', index=False)

df_fe[['customerID', 'tenure', 'MonthlyCharges', 'TotalCharges', 'Contract',
       'InternetService', 'ChurnProbability', 'CustomerSegment', 'Churn']]\
    .to_csv(f'{OUT_CSV}/customer_segments_full.csv', index=False)
print("Segmentation files saved.")

# --- Plot 11: Segmentation Pie ---
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Customer Segmentation Analysis', fontsize=14, fontweight='bold')
seg_colors = {'At Risk': '#F44336', 'Loyal': '#4CAF50', 'New': '#2196F3',
              'Stable': '#FF9800', 'Dormant': '#9E9E9E'}
seg_counts = df_fe['CustomerSegment'].value_counts()
colors_seg = [seg_colors.get(s, '#607D8B') for s in seg_counts.index]
axes[0].pie(seg_counts, labels=seg_counts.index, colors=colors_seg,
            autopct='%1.1f%%', startangle=90, textprops={'fontsize': 10})
axes[0].set_title('Segment Distribution')

x_pos = range(len(seg_summary))
bars = axes[1].bar(seg_summary['CustomerSegment'], seg_summary['AvgChurnProb'],
                    color=[seg_colors.get(s, '#607D8B') for s in seg_summary['CustomerSegment']],
                    alpha=0.85)
axes[1].set_title('Average Churn Probability by Segment')
axes[1].set_xlabel('Segment')
axes[1].set_ylabel('Avg Churn Probability')
axes[1].tick_params(axis='x', rotation=15)
for bar, val in zip(bars, seg_summary['AvgChurnProb']):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.2f}', ha='center', fontsize=9)
plt.tight_layout()
plt.savefig(f'{OUT_PLOTS}/11_customer_segmentation.png', dpi=150, bbox_inches='tight')
plt.close()
print("Plot 11 saved: customer_segmentation")

# --- Plot 12: Churn Prob Distribution by Segment ---
fig, ax = plt.subplots(figsize=(12, 6))
for seg, color in seg_colors.items():
    subset = df_fe[df_fe['CustomerSegment'] == seg]['ChurnProbability']
    if len(subset) > 0:
        ax.hist(subset, bins=30, alpha=0.6, color=color, label=seg, density=True)
ax.set_title('Churn Probability Distribution by Segment', fontsize=13, fontweight='bold')
ax.set_xlabel('Churn Probability')
ax.set_ylabel('Density')
ax.legend()
plt.tight_layout()
plt.savefig(f'{OUT_PLOTS}/12_churn_prob_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("Plot 12 saved: churn_prob_distribution")

# ═══════════════════════════════════════════════════════════════════════════
# PHASE 8 – BUSINESS INSIGHTS CSV FOR POWER BI
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  PHASE 8: BUSINESS INSIGHTS & POWER BI DATASETS")
print("="*60)

# 1. Contract & Churn
contract_churn = df.groupby('Contract').agg(
    TotalCustomers=('customerID', 'count'),
    Churned=('Churn', lambda x: (x == 'Yes').sum()),
    ChurnRate=('Churn', lambda x: round((x == 'Yes').mean() * 100, 2)),
    AvgMonthlyCharges=('MonthlyCharges', 'mean'),
    AvgTenure=('tenure', 'mean')
).round(2).reset_index()
contract_churn.to_csv(f'{OUT_CSV}/bi_contract_churn.csv', index=False)

# 2. Payment method & Churn
payment_churn = df.groupby('PaymentMethod').agg(
    TotalCustomers=('customerID', 'count'),
    ChurnRate=('Churn', lambda x: round((x == 'Yes').mean() * 100, 2)),
    AvgMonthlyCharges=('MonthlyCharges', 'mean')
).round(2).reset_index()
payment_churn.to_csv(f'{OUT_CSV}/bi_payment_churn.csv', index=False)

# 3. Internet Service & Churn
internet_churn = df.groupby('InternetService').agg(
    TotalCustomers=('customerID', 'count'),
    ChurnRate=('Churn', lambda x: round((x == 'Yes').mean() * 100, 2)),
    AvgMonthlyCharges=('MonthlyCharges', 'mean')
).round(2).reset_index()
internet_churn.to_csv(f'{OUT_CSV}/bi_internet_churn.csv', index=False)

# 4. Tenure band summary
df_fe['TenureBand'] = pd.cut(df_fe['tenure'],
    bins=[-1, 12, 24, 48, 72], labels=['0-12m', '13-24m', '25-48m', '49-72m'])
tenure_churn = df_fe.groupby('TenureBand', observed=True).agg(
    TotalCustomers=('customerID', 'count'),
    ChurnRate=('Churn', lambda x: round((x == 'Yes').mean() * 100, 2)),
    AvgMonthlyCharges=('MonthlyCharges', 'mean')
).round(2).reset_index()
tenure_churn.to_csv(f'{OUT_CSV}/bi_tenure_churn.csv', index=False)

# 5. Senior citizen impact
senior_churn = df.groupby('SeniorCitizen').agg(
    TotalCustomers=('customerID', 'count'),
    ChurnRate=('Churn', lambda x: round((x == 'Yes').mean() * 100, 2))
).round(2).reset_index()
senior_churn.to_csv(f'{OUT_CSV}/bi_senior_churn.csv', index=False)

print("Power BI CSV datasets saved:")
print("  bi_contract_churn.csv, bi_payment_churn.csv")
print("  bi_internet_churn.csv, bi_tenure_churn.csv, bi_senior_churn.csv")
print("  telecom_churn_cleaned.csv, customer_segments_full.csv")

# ═══════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  PROJECT SUMMARY")
print("="*60)
print(f"\nDataset: 7,043 customers | {df['Churn'].value_counts(normalize=True)['Yes']*100:.1f}% churn rate")
print(f"Best Model: {best_name}")
print(f"  Accuracy : {best['accuracy']:.4f}")
print(f"  F1 Score : {best['f1']:.4f}")
print(f"  ROC-AUC  : {best['roc_auc']:.4f}")
print(f"\nTop 3 Churn Drivers:")
for i, row in feat_imp.head(3).iterrows():
    print(f"  {i+1}. {row['Feature']} ({row['Importance']:.4f})")
print(f"\nCustomer Segments:")
for _, row in seg_summary.iterrows():
    print(f"  {row['CustomerSegment']}: {int(row['Count'])} customers | {row['AvgChurnProb']:.0%} avg churn risk")
print(f"\nAll outputs saved to /home/claude/telecom_churn_project/outputs/")
print("="*60)
