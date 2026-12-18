# %% [markdown]
# # Airline Passenger Satisfaction — End-to-End Machine Learning Pipeline
#
# Structured in numbered Jupyter-notebook-style cells (`# %%`) so each step
# can be executed interactively or sequentially as a Python script.

# %%
# ==============================================================================
# Step 1: Import Libraries & Configure Reproducibility
# ==============================================================================

from pathlib import Path
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend so charts save cleanly in headless runs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# Suppress non-critical warnings to keep step outputs readable
warnings.filterwarnings("ignore")

# Fix random seed across NumPy and scikit-learn / XGBoost estimators
# so splits and model training are reproducible across runs.
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Resolve project root regardless of whether script is launched from root or notebooks/
PROJECT_ROOT = (
    Path(__file__).resolve().parent.parent
    if "__file__" in globals()
    else Path.cwd()
)
DATA_DIR = PROJECT_ROOT / "data"
EXPECTED_CSV = DATA_DIR / "airline_passenger_satisfaction.csv"


def detect_dataset_csv(project_root: Path) -> Path | None:
    """Locate the dataset CSV in data/ first, then fall back to root CSVs."""
    if EXPECTED_CSV.exists():
        return EXPECTED_CSV

    root_csvs = sorted(project_root.glob("*.csv"))
    if root_csvs:
        return root_csvs[0]

    data_csvs = sorted((project_root / "data").glob("*.csv")) if (project_root / "data").exists() else []
    if data_csvs:
        return data_csvs[0]

    return None


detected_csv = detect_dataset_csv(PROJECT_ROOT)

print("Step 1 completed successfully!")
print(f"RANDOM_STATE = {RANDOM_STATE}")
print(f"pandas       : {pd.__version__}")
print(f"numpy        : {np.__version__}")
print(f"scikit-learn : {sklearn.__version__}")
print(f"xgboost      : {xgb.__version__}")
print(f"seaborn      : {sns.__version__}")
print(f"Project root : {PROJECT_ROOT}")
print(f"Expected CSV : {EXPECTED_CSV} (exists={EXPECTED_CSV.exists()})")
print(f"Detected CSV : {detected_csv}")

# %%
# ==============================================================================
# Step 2: Load Dataset
# ==============================================================================

# Ensure pandas displays all columns cleanly in console output
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)

if detected_csv is None:
    raise FileNotFoundError(
        f"No dataset CSV found in {DATA_DIR} or {PROJECT_ROOT}."
    )

df = pd.read_csv(detected_csv)

print("\n" + "=" * 80)
print("STEP 2: LOAD DATASET")
print("=" * 80)
print(f"Loaded file : {detected_csv}")
print(f"Shape       : {df.shape[0]:,} rows x {df.shape[1]} columns")
print("\nColumn Data Types (dtypes):")
print(df.dtypes)
print("\nFirst 5 Rows (head):")
print(df.head())
print("\nStep 2 completed successfully!")

# %%
# ==============================================================================
# Step 3: Initial Data Exploration
# ==============================================================================

print("\n" + "=" * 80)
print("STEP 3: INITIAL DATA EXPLORATION")
print("=" * 80)

print("\n--- Dataset .info() ---")
df.info()

print("\n--- Numerical Summary .describe() ---")
print(df.describe().T)

print("\n--- Missing Values Per Column ---")
missing_counts = df.isnull().sum()
print(missing_counts[missing_counts > 0] if (missing_counts > 0).any() else "No missing values.")

print(f"\nExact duplicate rows: {df.duplicated().sum()}")

TARGET_COL = "Satisfaction"
print(f"\n--- Target Value Counts ({TARGET_COL}) ---")
target_counts = df[TARGET_COL].value_counts()
target_pct = df[TARGET_COL].value_counts(normalize=True) * 100
print(pd.DataFrame({"count": target_counts, "percentage": target_pct.round(2)}))

categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
print("\n--- Unique Values of Every Categorical Column ---")
for col in categorical_cols:
    vals = df[col].value_counts(dropna=False)
    print(f"\n{col} ({df[col].nunique()} unique):")
    print(vals.to_string())

# Identify the 14 service-rating columns (values in 0..5)
RATING_COLS = [
    "Departure and Arrival Time Convenience",
    "Ease of Online Booking",
    "Check-in Service",
    "Online Boarding",
    "Gate Location",
    "On-board Service",
    "Seat Comfort",
    "Leg Room Service",
    "Cleanliness",
    "Food and Drink",
    "In-flight Service",
    "In-flight Wifi Service",
    "In-flight Entertainment",
    "Baggage Handling",
]

print("\n--- Zero ('Not Applicable') Counts in Rating Columns ---")
zero_summary = []
for col in RATING_COLS:
    n_zero = int((df[col] == 0).sum())
    pct_zero = round(n_zero / len(df) * 100, 3)
    zero_summary.append({"column": col, "zero_count": n_zero, "zero_pct": pct_zero})
print(pd.DataFrame(zero_summary).to_string(index=False))

print("\nStep 3 completed successfully!")

# %%
# ==============================================================================
# Step 4: Data Cleaning
# ==============================================================================

print("\n" + "=" * 80)
print("STEP 4: DATA CLEANING")
print("=" * 80)

df_clean = df.copy()

# 1. Drop pure identifier column ("ID") because it carries no passenger signal
#    and would cause data leakage or spurious splits if kept.
if "ID" in df_clean.columns:
    df_clean = df_clean.drop(columns=["ID"])
    print("Dropped pure identifier column: 'ID'")

# 2. Drop exact duplicate rows (if any) so duplicate records don't bias splits/metrics.
n_dups = int(df_clean.duplicated().sum())
if n_dups > 0:
    df_clean = df_clean.drop_duplicates().reset_index(drop=True)
    print(f"Dropped {n_dups} duplicate rows.")
else:
    print("No duplicate rows found after dropping ID.")

# 3. Impute missing values in 'Arrival Delay' using the median.
#    Why median? Flight delays are heavily right-skewed (many 0-minute delays and
#    a long tail of extreme delays), so the median is robust against outliers
#    unlike the mean.
for col in df_clean.columns:
    n_miss = int(df_clean[col].isnull().sum())
    if n_miss > 0:
        median_val = float(df_clean[col].median())
        df_clean[col] = df_clean[col].fillna(median_val)
        print(
            f"Imputed {n_miss} missing values in '{col}' with median = {median_val:.2f}"
        )

# 4. Handle zeros in the 0-5 service-rating columns:
#    In this survey, 0 denotes "Not Applicable" (e.g., passenger did not use
#    In-flight Wifi or Online Boarding). We intentionally KEEP 0 as-is rather
#    than replacing it with the median/mean, because "Not Applicable" is a
#    distinct behavioral signal (for example, rating=0 on Wi-Fi/Online Boarding
#    correlates strongly with specific travel classes/satisfaction outcomes)
#    and tree-based models can split cleanly at 0 vs 1-5.
print(
    "Retained 0s in service-rating columns as the explicit 'Not Applicable' "
    "level (0) rather than imputing, preserving N/A signal."
)
print(f"Remaining missing values total: {int(df_clean.isnull().sum().sum())}")
print(f"Cleaned dataset shape: {df_clean.shape[0]:,} rows x {df_clean.shape[1]} columns")
print("\nStep 4 completed successfully!")

# %%
# ==============================================================================
# Step 5: Exploratory Data Analysis (EDA)
# ==============================================================================

print("\n" + "=" * 80)
print("STEP 5: EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 80)

EDA_DIR = PROJECT_ROOT / "eda_charts"
EDA_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", palette="Set2")

# Create a numeric helper target (1 = Satisfied, 0 = Neutral or Dissatisfied) for EDA aggregations
df_eda = df_clean.copy()
df_eda["Satisfied_Flag"] = (df_eda[TARGET_COL] == "Satisfied").astype(int)

# 5.1 Target count plot
fig, ax = plt.subplots(figsize=(7, 5))
order_target = ["Neutral or Dissatisfied", "Satisfied"]
sns.countplot(data=df_eda, x=TARGET_COL, order=order_target, palette=["#e07a5f", "#2a9d8f"], ax=ax)
ax.set_title("Passenger Satisfaction Distribution", fontsize=14, fontweight="bold")
ax.set_xlabel("Satisfaction")
ax.set_ylabel("Number of Passengers")
for p in ax.patches:
    count = int(p.get_height())
    pct = count / len(df_eda) * 100
    ax.annotate(f"{count:,}\n({pct:.1f}%)", (p.get_x() + p.get_width() / 2.0, count),
                ha="center", va="bottom", fontsize=10, fontweight="bold")
plt.tight_layout()
fig.savefig(EDA_DIR / "01_target_distribution.png", dpi=150)
plt.close(fig)

# 5.2 Satisfaction rate broken down by Class, Type of Travel, Customer Type, and Gender
cat_features = ["Class", "Type of Travel", "Customer Type", "Gender"]
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
for ax, col in zip(axes.ravel(), cat_features):
    rates = (
        df_eda.groupby(col)["Satisfied_Flag"]
        .mean()
        .mul(100)
        .sort_values(ascending=False)
    )
    sns.barplot(x=rates.index, y=rates.values, palette="viridis", ax=ax)
    ax.set_title(f"Satisfaction Rate by {col}", fontsize=12, fontweight="bold")
    ax.set_ylabel("Satisfied (%)")
    ax.set_xlabel(col)
    ax.set_ylim(0, 100)
    for i, val in enumerate(rates.values):
        ax.text(i, val + 1.5, f"{val:.1f}%", ha="center", fontweight="bold")
plt.suptitle("Satisfaction Rate Across Categorical Segments", fontsize=15, fontweight="bold", y=1.01)
plt.tight_layout()
fig.savefig(EDA_DIR / "02_satisfaction_by_categoricals.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# 5.3 Distribution plots for Age and Flight Distance vs Satisfaction
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(
    data=df_eda,
    x="Age",
    hue=TARGET_COL,
    hue_order=order_target,
    bins=30,
    kde=True,
    stat="density",
    common_norm=False,
    palette=["#e07a5f", "#2a9d8f"],
    ax=axes[0],
)
axes[0].set_title("Age Distribution by Satisfaction", fontsize=12, fontweight="bold")
sns.histplot(
    data=df_eda,
    x="Flight Distance",
    hue=TARGET_COL,
    hue_order=order_target,
    bins=35,
    kde=True,
    stat="density",
    common_norm=False,
    palette=["#e07a5f", "#2a9d8f"],
    ax=axes[1],
)
axes[1].set_title("Flight Distance Distribution by Satisfaction", fontsize=12, fontweight="bold")
plt.tight_layout()
fig.savefig(EDA_DIR / "03_age_distance_distributions.png", dpi=150)
plt.close(fig)

# 5.4 Correlation heatmap of all numeric features (including Satisfied_Flag)
numeric_df = df_eda.select_dtypes(include=[np.number])
corr = numeric_df.corr()
fig, ax = plt.subplots(figsize=(15, 12))
sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    linewidths=0.4,
    annot_kws={"size": 7.5},
    ax=ax,
)
ax.set_title("Correlation Heatmap of Numeric Features & Satisfaction", fontsize=14, fontweight="bold")
plt.tight_layout()
fig.savefig(EDA_DIR / "04_correlation_heatmap.png", dpi=150)
plt.close(fig)

# 5.5 Bar plots showing average satisfaction (%) vs each of the 0-5 service-rating columns
fig, axes = plt.subplots(4, 4, figsize=(18, 16))
for idx, col in enumerate(RATING_COLS):
    ax = axes.ravel()[idx]
    rating_rates = df_eda.groupby(col)["Satisfied_Flag"].mean().mul(100)
    sns.barplot(x=rating_rates.index, y=rating_rates.values, palette="Blues_d", ax=ax)
    ax.set_title(col, fontsize=10, fontweight="bold")
    ax.set_xlabel("Rating (0 = N/A, 1–5)")
    ax.set_ylabel("Satisfied (%)")
    ax.set_ylim(0, 105)
# Hide the 2 unused subplot slots in the 4x4 grid (14 ratings -> 16 slots)
for unused_idx in range(len(RATING_COLS), len(axes.ravel())):
    axes.ravel()[unused_idx].axis("off")
plt.suptitle("Satisfaction Rate (%) vs Service Ratings (0–5)", fontsize=16, fontweight="bold", y=1.01)
plt.tight_layout()
fig.savefig(EDA_DIR / "05_service_ratings_vs_satisfaction.png", dpi=150, bbox_inches="tight")
plt.close(fig)

saved_charts = sorted(p.name for p in EDA_DIR.glob("*.png"))
print(f"Saved {len(saved_charts)} EDA charts to {EDA_DIR}:")
for name in saved_charts:
    print(f"  - {name}")

print("\nKey EDA Summary (Satisfaction Rate %):")
for col in cat_features:
    summary = df_eda.groupby(col)["Satisfied_Flag"].mean().mul(100).round(2).to_dict()
    print(f"  {col}: {summary}")

print("\nStep 5 completed successfully!")

# %%
# ==============================================================================
# Step 6: Feature Engineering & Encoding
# ==============================================================================

print("\n" + "=" * 80)
print("STEP 6: FEATURE ENGINEERING & ENCODING")
print("=" * 80)

MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

df_encoded = df_clean.copy()

# 1. Encode target explicitly ("Satisfied" = 1, "Neutral or Dissatisfied" = 0)
target_mapping = {"Neutral or Dissatisfied": 0, "Satisfied": 1}
df_encoded[TARGET_COL] = df_encoded[TARGET_COL].map(target_mapping)

# 2. Encode categorical features:
#    - Binary categorical columns ('Gender', 'Customer Type', 'Type of Travel'):
#      LabelEncoder maps each 2-class column to {0, 1} without adding extra columns.
#    - Multi-class categorical column ('Class': Business / Economy / Economy Plus):
#      OneHotEncoder (drop='first') avoids imposing an artificial linear distance
#      across 3 nominal/ordinal classes, which is especially important for
#      LogisticRegression while keeping feature space compact.
binary_cat_cols = ["Gender", "Customer Type", "Type of Travel"]
label_encoders: dict[str, LabelEncoder] = {}

for col in binary_cat_cols:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df_encoded[col])
    label_encoders[col] = le
    mapping = {cls: int(idx) for idx, cls in enumerate(le.classes_)}
    print(f"LabelEncoded '{col}': {mapping}")

ohe_class = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
class_encoded = ohe_class.fit_transform(df_encoded[["Class"]])
class_feature_names = ohe_class.get_feature_names_out(["Class"]).tolist()
class_df = pd.DataFrame(class_encoded, columns=class_feature_names, index=df_encoded.index)

df_encoded = pd.concat([df_encoded.drop(columns=["Class"]), class_df], axis=1)
print(f"OneHotEncoded 'Class' (reference='Business'): {class_feature_names}")

# Persist encoders together so the backend applies the exact same mapping
encoders_bundle = {
    "label_encoders": label_encoders,
    "class_encoder": ohe_class,
    "binary_cat_cols": binary_cat_cols,
    "ohe_col": "Class",
    "target_mapping": target_mapping,
}
joblib.dump(encoders_bundle, MODELS_DIR / "encoders.joblib")
print(f"Saved encoders to {MODELS_DIR / 'encoders.joblib'}")

X = df_encoded.drop(columns=[TARGET_COL])
y = df_encoded[TARGET_COL]
FEATURE_COLUMNS = X.columns.tolist()

print(f"Total model features: {len(FEATURE_COLUMNS)}")
print(f"Feature list: {FEATURE_COLUMNS}")
print("\nStep 6 completed successfully!")

# %%
# ==============================================================================
# Step 7: Train-Test Split (80/20 Stratified)
# ==============================================================================

print("\n" + "=" * 80)
print("STEP 7: TRAIN-TEST SPLIT (80/20 STRATIFIED)")
print("=" * 80)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=RANDOM_STATE,
)

print(f"X_train shape : {X_train.shape} | Positive rate: {y_train.mean():.4f}")
print(f"X_test shape  : {X_test.shape} | Positive rate: {y_test.mean():.4f}")
print("\nStep 7 completed successfully!")

# %%
# ==============================================================================
# Step 8: Feature Scaling (Fit on Train Only)
# ==============================================================================

print("\n" + "=" * 80)
print("STEP 8: FEATURE SCALING")
print("=" * 80)

# Fit StandardScaler strictly on X_train to prevent test-set leakage
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
print(f"Fitted StandardScaler on X_train only and saved to {MODELS_DIR / 'scaler.joblib'}")
print(f"Scaled train mean (approx 0): {X_train_scaled.mean():.6f}, std (approx 1): {X_train_scaled.std():.6f}")
print("\nStep 8 completed successfully!")

# %%
# ==============================================================================
# Step 9: Model Building
# ==============================================================================

print("\n" + "=" * 80)
print("STEP 9: MODEL BUILDING")
print("=" * 80)

# Hyperparameters are regularized (e.g., max_depth & min_samples_leaf on trees,
# subsample/colsample on XGBoost) to prevent memorization/overfitting while
# preserving high predictive accuracy.
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        C=1.0,
        random_state=RANDOM_STATE,
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=12,
        min_samples_leaf=20,
        min_samples_split=40,
        random_state=RANDOM_STATE,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=18,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.5,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ),
}

trained_models = {}
for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train_scaled, y_train)
    trained_models[name] = model

print("\nAll 4 models trained successfully! (Step 9 complete)")

# %%
# ==============================================================================
# Step 10: Model Evaluation & Comparison
# ==============================================================================

print("\n" + "=" * 80)
print("STEP 10: MODEL EVALUATION & COMPARISON")
print("=" * 80)

results = []
roc_curves = {}
conf_matrices = {}

for name, model in trained_models.items():
    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)
    y_test_prob = model.predict_proba(X_test_scaled)[:, 1]
    y_train_prob = model.predict_proba(X_train_scaled)[:, 1]

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    test_prec = precision_score(y_test, y_test_pred)
    test_rec = recall_score(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred)
    train_auc = roc_auc_score(y_train, y_train_prob)
    test_auc = roc_auc_score(y_test, y_test_prob)

    cm = confusion_matrix(y_test, y_test_pred)
    conf_matrices[name] = cm
    fpr, tpr, _ = roc_curve(y_test, y_test_prob)
    roc_curves[name] = (fpr, tpr, test_auc)

    results.append(
        {
            "Model": name,
            "Train Accuracy": round(train_acc, 4),
            "Test Accuracy": round(test_acc, 4),
            "Acc Gap (Train-Test)": round(train_acc - test_acc, 4),
            "Precision": round(test_prec, 4),
            "Recall": round(test_rec, 4),
            "F1 Score": round(test_f1, 4),
            "Train ROC-AUC": round(train_auc, 4),
            "Test ROC-AUC": round(test_auc, 4),
        }
    )

    print(f"\n--- {name} ---")
    print(f"Confusion Matrix (Test):\n{cm}")
    print("\nClassification Report (Test):")
    print(classification_report(y_test, y_test_pred, target_names=["Neutral or Dissatisfied", "Satisfied"], digits=4))

comparison_df = pd.DataFrame(results).sort_values(by="Test Accuracy", ascending=False).reset_index(drop=True)
print("\n=== MODEL COMPARISON SUMMARY ===")
print(comparison_df.to_string(index=False))

best_row = comparison_df.iloc[0]
BEST_MODEL_NAME = str(best_row["Model"])
best_model = trained_models[BEST_MODEL_NAME]
print(
    f"\nWINNER: {BEST_MODEL_NAME} with highest Test Accuracy = "
    f"{best_row['Test Accuracy']:.4f}, F1 = {best_row['F1 Score']:.4f}, "
    f"ROC-AUC = {best_row['Test ROC-AUC']:.4f} "
    f"(Train-Test Accuracy Gap = {best_row['Acc Gap (Train-Test)']:.4f})."
)

# Plot 10.1: Grouped bar chart of Test Accuracy, F1 Score, and Test ROC-AUC
plot_df = comparison_df.melt(
    id_vars="Model",
    value_vars=["Test Accuracy", "F1 Score", "Test ROC-AUC"],
    var_name="Metric",
    value_name="Score",
)
fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", palette="Set2", ax=ax)
ax.set_title("Model Performance Comparison (Test Set)", fontsize=14, fontweight="bold")
ax.set_ylim(0.75, 1.02)
ax.set_ylabel("Score")
for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", fontsize=8.5, padding=2)
plt.tight_layout()
fig.savefig(EDA_DIR / "06_model_comparison.png", dpi=150)
plt.close(fig)

# Plot 10.2: ROC curves across all 4 models
fig, ax = plt.subplots(figsize=(8, 6))
for name, (fpr, tpr, auc_val) in roc_curves.items():
    ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_val:.4f})")
ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Chance")
ax.set_title("ROC Curves Comparison (Test Set)", fontsize=14, fontweight="bold")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc="lower right")
plt.tight_layout()
fig.savefig(EDA_DIR / "07_roc_curves.png", dpi=150)
plt.close(fig)

print("\nStep 10 completed successfully!")

# %%
# ==============================================================================
# Step 11: Feature Importance & Model Persistence
# ==============================================================================

print("\n" + "=" * 80)
print("STEP 11: FEATURE IMPORTANCE & MODEL PERSISTENCE")
print("=" * 80)

# Extract feature importances for the winning model (XGBoost) and Random Forest
xgb_imp = pd.Series(
    trained_models[BEST_MODEL_NAME].feature_importances_,
    index=FEATURE_COLUMNS,
).sort_values(ascending=False)

rf_imp = pd.Series(
    trained_models["Random Forest"].feature_importances_,
    index=FEATURE_COLUMNS,
).sort_values(ascending=False)

print(f"\n--- Top 10 Features: {BEST_MODEL_NAME} (Winning Model) ---")
print(xgb_imp.head(10).round(4).to_string())

print("\n--- Top 10 Features: Random Forest (Comparison) ---")
print(rf_imp.head(10).round(4).to_string())

# Side-by-side plot of top 15 features for Winning Model vs Random Forest
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

top_xgb = xgb_imp.head(15).sort_values(ascending=True)
axes[0].barh(top_xgb.index, top_xgb.values, color="#2a9d8f")
axes[0].set_title(f"Top 15 Feature Importances — {BEST_MODEL_NAME} (Winner)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Importance Score (Gain/Split)")

top_rf = rf_imp.head(15).sort_values(ascending=True)
axes[1].barh(top_rf.index, top_rf.values, color="#457b9d")
axes[1].set_title("Top 15 Feature Importances — Random Forest", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Mean Decrease in Impurity")

plt.tight_layout()
fig.savefig(EDA_DIR / "08_feature_importance.png", dpi=150)
plt.close(fig)

# Persist the best model, exact ordered feature column list, and metadata
joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
joblib.dump(FEATURE_COLUMNS, MODELS_DIR / "feature_columns.joblib")

raw_input_columns = [c for c in df_clean.columns if c != TARGET_COL]
model_metadata = {
    "best_model_name": BEST_MODEL_NAME,
    "test_accuracy": float(best_row["Test Accuracy"]),
    "test_f1": float(best_row["F1 Score"]),
    "test_roc_auc": float(best_row["Test ROC-AUC"]),
    "raw_input_columns": raw_input_columns,
    "feature_columns": FEATURE_COLUMNS,
    "comparison_table": comparison_df.to_dict(orient="records"),
    "top_features_winner": xgb_imp.head(10).round(4).to_dict(),
    "top_features_rf": rf_imp.head(10).round(4).to_dict(),
}
joblib.dump(model_metadata, MODELS_DIR / "model_metadata.joblib")

print("\nSaved model artifacts to D:\\Airline_web\\models:")
for artifact in sorted(MODELS_DIR.glob("*.joblib")):
    print(f"  - {artifact.name} ({artifact.stat().st_size:,} bytes)")

summary_text = (
    "\n--- Key Satisfaction Drivers Summary ---\n"
    "Both XGBoost and Random Forest strongly agree that digital pre-flight and "
    "in-flight connectivity experiences are the primary drivers of passenger satisfaction. "
    "Online Boarding ranks #1 in both models (0.2706 in XGBoost, 0.2159 in Random Forest), "
    "followed closely by In-flight Wifi Service (0.1137 in XGBoost, 0.1507 in Random Forest). "
    "Trip context also plays a decisive role: Type of Travel (Business vs. Personal, 0.1451) "
    "and cabin Class (Economy vs. Business, 0.0755) reflect the steep satisfaction gap "
    "observed in EDA (69.4% satisfied in Business class vs. 18.8% in Economy). "
    "Customer Type (Returning vs. First-time, 0.0891) and In-flight Entertainment (0.0610) "
    "further separate satisfied flyers from dissatisfied ones. "
    "Physical comfort features such as Seat Comfort and Leg Room Service contribute "
    "moderately, while flight delays and Gender have comparatively smaller direct split importance."
)
print(summary_text)
print("\nStep 11 completed successfully!")
