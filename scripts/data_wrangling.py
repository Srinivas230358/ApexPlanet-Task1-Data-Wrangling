# =========================================================
# APEX PLANET - TASK 1
# DATA IMMERSION & WRANGLING PROJECT
# =========================================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# =========================
# PROJECT DIRECTORY SETUP
# =========================

print("\nCreating Project Folders...\n")

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

folders = [
    os.path.join(BASE_DIR, "data", "cleaned"),
    os.path.join(BASE_DIR, "outputs", "data_dictionary"),
    os.path.join(BASE_DIR, "outputs", "reports"),
    os.path.join(BASE_DIR, "outputs", "charts")
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

print("Folders Created Successfully!")

# =========================
# LOAD DATASET
# =========================

print("\nLoading Dataset...\n")

file_path = os.path.join(
    BASE_DIR,
    "data",
    "raw",
    "Sample - Superstore.csv"
)

print("Dataset Path:")
print(file_path)

df = pd.read_csv(file_path, encoding="latin1")

print("\nDataset Loaded Successfully!")

# =========================
# BASIC DATASET INFO
# =========================

print("\n==============================")
print("DATASET INFORMATION")
print("==============================\n")

print("First 5 Rows:\n")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:\n")
print(df.dtypes)

# =========================
# SAVE DATASET INFO
# =========================

dataset_info_path = os.path.join(
    BASE_DIR,
    "outputs",
    "reports",
    "dataset_info.txt"
)

with open(dataset_info_path, "w", encoding="utf-8") as f:

    f.write("DATASET INFORMATION\n")
    f.write("========================\n\n")

    f.write(f"Dataset Shape: {df.shape}\n\n")

    f.write("Column Names:\n")
    for col in df.columns:
        f.write(f"- {col}\n")

    f.write("\nData Types:\n")
    f.write(str(df.dtypes))

print("\nDataset Info Saved!")

# =========================
# CREATE DATA DICTIONARY
# =========================

print("\nCreating Data Dictionary...\n")

data_dictionary = pd.DataFrame({
    "Column_Name": df.columns,
    "Data_Type": df.dtypes.astype(str),
    "Missing_Values": df.isnull().sum().values,
    "Unique_Values": df.nunique().values
})

data_dictionary_path = os.path.join(
    BASE_DIR,
    "outputs",
    "data_dictionary",
    "data_dictionary.csv"
)

data_dictionary.to_csv(
    data_dictionary_path,
    index=False
)

print("Data Dictionary Saved!")

# =========================
# MISSING VALUES ANALYSIS
# =========================

print("\nChecking Missing Values...\n")

missing_values = df.isnull().sum()

missing_report = pd.DataFrame({
    "Column_Name": missing_values.index,
    "Missing_Values": missing_values.values
})

missing_report_path = os.path.join(
    BASE_DIR,
    "outputs",
    "reports",
    "missing_values_report.csv"
)

missing_report.to_csv(
    missing_report_path,
    index=False
)

print(missing_report)

# =========================
# HANDLE MISSING VALUES
# =========================

print("\nHandling Missing Values...\n")

# Object Columns
for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].fillna("Unknown")

# Numeric Columns
for col in df.select_dtypes(include=np.number).columns:
    df[col] = df[col].fillna(df[col].median())

print("Missing Values Handled!")

# =========================
# DUPLICATE ANALYSIS
# =========================

print("\nChecking Duplicate Rows...\n")

duplicates = df.duplicated().sum()

duplicate_report_path = os.path.join(
    BASE_DIR,
    "outputs",
    "reports",
    "duplicate_report.txt"
)

with open(duplicate_report_path, "w") as f:
    f.write(f"Total Duplicate Rows Found: {duplicates}\n")

print(f"Duplicate Rows Found: {duplicates}")

# Remove Duplicates
df.drop_duplicates(inplace=True)

print("Duplicate Rows Removed!")

# =========================
# STANDARDIZE COLUMN NAMES
# =========================

print("\nStandardizing Column Names...\n")

df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

print("Column Names Standardized!")

# =========================
# CONVERT DATE COLUMNS
# =========================

print("\nConverting Date Columns...\n")

df['order_date'] = pd.to_datetime(df['order_date'])
df['ship_date'] = pd.to_datetime(df['ship_date'])

print("Date Columns Converted!")

# =========================
# FEATURE ENGINEERING
# =========================

print("\nCreating New Features...\n")

# Order Year
df['order_year'] = df['order_date'].dt.year

# Order Month
df['order_month'] = df['order_date'].dt.month

# Profit Margin
df['profit_margin'] = (
    (df['profit'] / df['sales']) * 100
)

print("Feature Engineering Completed!")

# =========================
# OUTLIER DETECTION
# =========================

print("\nDetecting Outliers...\n")

Q1 = df['sales'].quantile(0.25)
Q3 = df['sales'].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - (1.5 * IQR)
upper_bound = Q3 + (1.5 * IQR)

outliers = df[
    (df['sales'] < lower_bound) |
    (df['sales'] > upper_bound)
]

outlier_report_path = os.path.join(
    BASE_DIR,
    "outputs",
    "reports",
    "outlier_report.csv"
)

outliers.to_csv(
    outlier_report_path,
    index=False
)

print(f"Total Outliers Found: {len(outliers)}")

# =========================
# GENERATE CHARTS
# =========================

print("\nGenerating Charts...\n")

# Sales Distribution Chart
plt.figure(figsize=(8, 5))

plt.hist(df['sales'], bins=30)

plt.title("Sales Distribution")
plt.xlabel("Sales")
plt.ylabel("Frequency")

sales_chart_path = os.path.join(
    BASE_DIR,
    "outputs",
    "charts",
    "sales_distribution.png"
)

plt.savefig(sales_chart_path)

plt.close()

# Profit Distribution Chart
plt.figure(figsize=(8, 5))

plt.hist(df['profit'], bins=30)

plt.title("Profit Distribution")
plt.xlabel("Profit")
plt.ylabel("Frequency")

profit_chart_path = os.path.join(
    BASE_DIR,
    "outputs",
    "charts",
    "profit_distribution.png"
)

plt.savefig(profit_chart_path)

plt.close()

print("Charts Generated Successfully!")

# =========================
# SAVE CLEANED DATASET
# =========================

print("\nSaving Cleaned Dataset...\n")

cleaned_dataset_path = os.path.join(
    BASE_DIR,
    "data",
    "cleaned",
    "cleaned_superstore.csv"
)

df.to_csv(
    cleaned_dataset_path,
    index=False
)

print("Cleaned Dataset Saved!")

# =========================
# GENERATE SUMMARY REPORT
# =========================

print("\nGenerating Summary Report...\n")

summary_report = f"""
==================================================
APEX PLANET TASK 1 - SUMMARY REPORT
==================================================

Original Dataset Shape:
{df.shape}

Total Duplicate Rows Removed:
{duplicates}

Total Missing Values After Cleaning:
{df.isnull().sum()}

Features Created:
1. order_year
2. order_month
3. profit_margin

Total Outliers Found:
{len(outliers)}

Dataset Successfully Cleaned and Transformed.
"""

summary_report_path = os.path.join(
    BASE_DIR,
    "outputs",
    "reports",
    "summary_report.txt"
)

with open(summary_report_path, "w", encoding="utf-8") as f:
    f.write(summary_report)

print("Summary Report Saved!")

# =========================
# FINAL SUCCESS MESSAGE
# =========================

print("\n======================================")
print("TASK 1 COMPLETED SUCCESSFULLY!")
print("======================================")

print("\nGenerated Files:\n")

print("1. Cleaned Dataset")
print("2. Data Dictionary")
print("3. Missing Values Report")
print("4. Duplicate Report")
print("5. Outlier Report")
print("6. Charts")
print("7. Summary Report")