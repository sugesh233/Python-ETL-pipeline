"""
ETL Pipeline: Data Preprocessing, Transformation, and Loading
=============================================================
Uses Pandas for data manipulation and scikit-learn for preprocessing.

Pipeline stages:
  1. EXTRACT  — Load data from CSV (or generate a sample dataset)
  2. TRANSFORM — Clean, encode, scale, and engineer features
  3. LOAD      — Save processed data to output CSV + summary report
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    LabelEncoder,
    OneHotEncoder,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from datetime import datetime

# ─── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Config ─────────────────────────────────────────────────────────────────
INPUT_FILE = "data/raw_data.csv"
OUTPUT_DIR = "data/output"
REPORT_FILE = os.path.join(OUTPUT_DIR, "pipeline_report.txt")
PROCESSED_FILE = os.path.join(OUTPUT_DIR, "processed_data.csv")
PLOT_FILE = os.path.join(OUTPUT_DIR, "feature_distributions.png")

# Column definitions (auto-detected if not specified)
NUMERIC_COLS = ["age", "salary", "years_experience", "performance_score"]
CATEGORICAL_COLS = ["department", "gender", "education_level"]
TARGET_COL = "promoted"
DROP_COLS = ["employee_id", "hire_date_raw"]


# ═══════════════════════════════════════════════════════════════════════════
# STAGE 1: EXTRACT
# ═══════════════════════════════════════════════════════════════════════════

def generate_sample_data(n_rows: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic HR dataset for demonstration."""
    rng = np.random.default_rng(seed)

    departments = ["Engineering", "Sales", "HR", "Finance", "Marketing"]
    genders = ["Male", "Female", "Non-binary"]
    education = ["High School", "Bachelor", "Master", "PhD"]

    ages = rng.integers(22, 62, n_rows).astype(float)
    experience = (ages - 22 + rng.integers(0, 5, n_rows)).clip(0, 40).astype(float)
    salary = (30_000 + experience * 2_500 + rng.normal(0, 8_000, n_rows)).clip(20_000)
    perf = rng.uniform(1.0, 5.0, n_rows).round(2)
    promoted = ((perf > 3.5) & (experience > 3) & (salary > 55_000)).astype(int)

    # Introduce realistic messiness
    miss_mask = rng.random(n_rows) < 0.06
    salary[miss_mask] = np.nan
    miss_mask2 = rng.random(n_rows) < 0.04
    perf[miss_mask2] = np.nan

    df = pd.DataFrame({
        "employee_id":       [f"EMP{i:04d}" for i in range(1, n_rows + 1)],
        "age":               ages,
        "gender":            rng.choice(genders, n_rows, p=[0.50, 0.45, 0.05]),
        "education_level":   rng.choice(education, n_rows, p=[0.15, 0.50, 0.28, 0.07]),
        "department":        rng.choice(departments, n_rows),
        "years_experience":  experience,
        "salary":            salary.round(2),
        "performance_score": perf,
        "hire_date_raw":     [f"2024-{rng.integers(1,13):02d}-{rng.integers(1,29):02d}"
                              for _ in range(n_rows)],
        "promoted":          promoted,
    })
    return df


def extract(filepath: str) -> pd.DataFrame:
    """Load data from CSV; fall back to generated sample if file not found."""
    os.makedirs("data", exist_ok=True)
    if os.path.exists(filepath):
        logger.info(f"EXTRACT: Reading data from '{filepath}'")
        df = pd.read_csv(filepath)
    else:
        logger.warning(
            f"EXTRACT: '{filepath}' not found — generating sample dataset."
        )
        df = generate_sample_data()
        df.to_csv(filepath, index=False)
        logger.info(f"EXTRACT: Sample data saved to '{filepath}'")

    logger.info(f"EXTRACT: Loaded {len(df):,} rows × {len(df.columns)} columns")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# STAGE 2: TRANSFORM
# ═══════════════════════════════════════════════════════════════════════════

class ETLTransformer:
    """Stateful transformer that records all operations for the report."""

    def __init__(self):
        self.report_lines: list[str] = []
        self.numeric_cols: list[str] = []
        self.categorical_cols: list[str] = []
        self.preprocessor = None

    # ── helpers ─────────────────────────────────────────────────────────────

    def _log(self, msg: str):
        logger.info(msg)
        self.report_lines.append(msg)

    def _section(self, title: str):
        sep = "─" * 60
        self.report_lines.extend(["", sep, f"  {title}", sep])

    # ── steps ───────────────────────────────────────────────────────────────

    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        self._section("1. Duplicate Removal")
        before = len(df)
        df = df.drop_duplicates()
        removed = before - len(df)
        self._log(f"Removed {removed} duplicate rows (kept {len(df):,})")
        return df

    def drop_columns(self, df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        self._section("2. Column Dropping")
        existing = [c for c in cols if c in df.columns]
        df = df.drop(columns=existing)
        self._log(f"Dropped columns: {existing}")
        return df

    def profile_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        self._section("3. Missing Value Profile")
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if missing.empty:
            self._log("No missing values detected.")
        else:
            for col, cnt in missing.items():
                pct = cnt / len(df) * 100
                self._log(f"  {col:25s}: {cnt:4d} missing ({pct:.1f}%)")
        return df

    def detect_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Auto-detect numeric and categorical columns if not overridden."""
        self._section("4. Column Type Detection")
        self.numeric_cols = [
            c for c in NUMERIC_COLS
            if c in df.columns and c != TARGET_COL
        ]
        self.categorical_cols = [
            c for c in CATEGORICAL_COLS if c in df.columns
        ]
        self._log(f"Numeric    : {self.numeric_cols}")
        self._log(f"Categorical: {self.categorical_cols}")
        return df

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        self._section("5. Feature Engineering")

        if "age" in df.columns and "years_experience" in df.columns:
            df["experience_ratio"] = (
                df["years_experience"] / df["age"].replace(0, np.nan)
            ).round(4)
            self.numeric_cols.append("experience_ratio")
            self._log("Created 'experience_ratio' = years_experience / age")

        if "salary" in df.columns and "years_experience" in df.columns:
            df["salary_per_year_exp"] = (
                df["salary"] / (df["years_experience"] + 1)
            ).round(2)
            self.numeric_cols.append("salary_per_year_exp")
            self._log("Created 'salary_per_year_exp' = salary / (years_experience + 1)")

        if "performance_score" in df.columns and "salary" in df.columns:
            df["perf_salary_index"] = (
                df["performance_score"] * df["salary"] / 1_000
            ).round(4)
            self.numeric_cols.append("perf_salary_index")
            self._log("Created 'perf_salary_index' = performance_score × salary / 1000")

        return df

    def remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove rows where any numeric column is beyond 3 σ from the mean."""
        self._section("6. Outlier Removal (IQR method)")
        before = len(df)
        for col in self.numeric_cols:
            if col not in df.columns:
                continue
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - 3 * iqr, q3 + 3 * iqr
            df = df[(df[col].isna()) | ((df[col] >= lower) & (df[col] <= upper))]
        removed = before - len(df)
        self._log(f"Removed {removed} outlier rows (kept {len(df):,})")
        return df

    def build_sklearn_pipeline(self) -> ColumnTransformer:
        """Build a scikit-learn preprocessing pipeline."""
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
        ])
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_pipeline,  self.numeric_cols),
                ("cat", categorical_pipeline, self.categorical_cols),
            ],
            remainder="passthrough",
        )
        return preprocessor

    def apply_sklearn_pipeline(self, df: pd.DataFrame) -> pd.DataFrame:
        self._section("7. Scikit-learn Preprocessing Pipeline")
        self._log("Pipeline steps:")
        self._log("  Numeric  → SimpleImputer(median) → StandardScaler")
        self._log("  Categorical → SimpleImputer(most_frequent) → OneHotEncoder")

        self.preprocessor = self.build_sklearn_pipeline()

        feature_df = df[self.numeric_cols + self.categorical_cols]
        transformed = self.preprocessor.fit_transform(feature_df)

        # Reconstruct column names
        ohe = self.preprocessor.named_transformers_["cat"]["encoder"]
        cat_feature_names = list(ohe.get_feature_names_out(self.categorical_cols))
        all_feature_names = self.numeric_cols + cat_feature_names

        processed = pd.DataFrame(transformed, columns=all_feature_names, index=df.index)

        # Reattach target and any passthrough columns
        if TARGET_COL in df.columns:
            processed[TARGET_COL] = df[TARGET_COL].values

        self._log(f"Output shape: {processed.shape[0]:,} rows × {processed.shape[1]} columns")
        return processed

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self._section("TRANSFORM STAGE")
        df = self.remove_duplicates(df)
        df = self.drop_columns(df, DROP_COLS)
        df = self.profile_missing(df)
        df = self.detect_columns(df)
        df = self.engineer_features(df)
        df = self.remove_outliers(df)
        df = self.apply_sklearn_pipeline(df)
        self._section("TRANSFORM COMPLETE")
        self._log(f"Final dataset: {df.shape[0]:,} rows × {df.shape[1]} features")
        return df


# ═══════════════════════════════════════════════════════════════════════════
# STAGE 3: LOAD
# ═══════════════════════════════════════════════════════════════════════════

def plot_distributions(df_raw: pd.DataFrame, numeric_cols: list[str], out_path: str):
    """Save a grid of distribution plots for numeric features."""
    valid = [c for c in numeric_cols if c in df_raw.columns]
    if not valid:
        return
    n = len(valid)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    axes = np.array(axes).flatten()
    for ax, col in zip(axes, valid):
        data = df_raw[col].dropna()
        ax.hist(data, bins=30, color="#4C72B0", edgecolor="white", alpha=0.85)
        ax.set_title(col, fontsize=11, fontweight="bold")
        ax.set_xlabel("Value")
        ax.set_ylabel("Count")
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[len(valid):]:
        ax.set_visible(False)
    fig.suptitle("Feature Distributions (Pre-Transform)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


def load(df_processed: pd.DataFrame, df_raw: pd.DataFrame, transformer: ETLTransformer):
    """Save processed data, write a report, and generate plots."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Save processed CSV
    df_processed.to_csv(PROCESSED_FILE, index=False)
    logger.info(f"LOAD: Processed data saved to '{PROCESSED_FILE}'")

    # Save distribution plots from pre-transformed data
    plot_distributions(df_raw, NUMERIC_COLS, PLOT_FILE)
    logger.info(f"LOAD: Distribution plot saved to '{PLOT_FILE}'")

    # Write report
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("  ETL PIPELINE REPORT\n")
        f.write(f"  Run timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n\n")
        f.write("\n".join(transformer.report_lines))
        f.write("\n\n" + "=" * 60 + "\n")
        f.write("  OUTPUT FILES\n")
        f.write("=" * 60 + "\n")
        f.write(f"  Processed data : {PROCESSED_FILE}\n")
        f.write(f"  Pipeline report: {REPORT_FILE}\n")
        f.write(f"  Feature plots  : {PLOT_FILE}\n")

    logger.info(f"LOAD: Pipeline report saved to '{REPORT_FILE}'")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def run_pipeline():
    logger.info("=" * 60)
    logger.info("  ETL PIPELINE STARTING")
    logger.info("=" * 60)

    # 1. Extract
    df_raw = extract(INPUT_FILE)
    df_raw_snapshot = df_raw.copy()

    # 2. Transform
    transformer = ETLTransformer()
    df_processed = transformer.transform(df_raw)

    # 3. Load
    load(df_processed, df_raw_snapshot, transformer)

    logger.info("=" * 60)
    logger.info("  ETL PIPELINE COMPLETE")
    logger.info(f"  Rows    : {len(df_processed):,}")
    logger.info(f"  Columns : {len(df_processed.columns)}")
    logger.info(f"  Output  : {OUTPUT_DIR}/")
    logger.info("=" * 60)

    return df_processed


if __name__ == "__main__":
    run_pipeline()
