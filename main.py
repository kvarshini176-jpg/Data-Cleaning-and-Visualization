"""
Data Cleaning & Visualization Project
Dataset expected: Dataset/hotel_bookings.csv
Run: python main.py
"""

from pathlib import Path
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Dataset"
VIS_DIR = ROOT / "Visualizations"
REPORT_DIR = ROOT / "Report"
RAW_FILE = DATA_DIR / "hotel_bookings.csv"
CLEAN_FILE = DATA_DIR / "cleaned_hotel_bookings.csv"

for folder in (DATA_DIR, VIS_DIR, REPORT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def save_plot(filename):
    """Save the current plot in the Visualizations folder."""
    plt.tight_layout()
    plt.savefig(VIS_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    print("=" * 65)
    print("DATA CLEANING & VISUALIZATION PROJECT")
    print("=" * 65)

    if not RAW_FILE.exists():
        print(f"\nERROR: Dataset not found: {RAW_FILE}")
        print("Download the Hotel Booking Demand CSV and save it as:")
        print("Dataset/hotel_bookings.csv")
        return

    # 1. Load raw data
    df = pd.read_csv(RAW_FILE)
    df.columns = df.columns.str.strip().str.lower()

    print("\n1. RAW DATA OVERVIEW")
    print("-" * 40)
    print("Rows and columns:", df.shape)
    print("\nFirst five rows:\n", df.head())
    print("\nData types and non-null counts:")
    df.info()
    print("\nNumerical summary:\n", df.describe(include="all").T)

    original_rows = len(df)
    original_columns = len(df.columns)

    # Check that important columns from the selected dataset exist
    required_columns = [
        "hotel", "is_canceled", "lead_time", "arrival_date_month",
        "adults", "children", "babies", "country", "adr",
        "stays_in_weekend_nights", "stays_in_week_nights"
    ]
    missing_required = [col for col in required_columns if col not in df.columns]
    if missing_required:
        print("\nERROR: This does not appear to be the expected Hotel Booking Demand dataset.")
        print("Missing columns:", missing_required)
        print("Please check that you downloaded the correct hotel_bookings.csv file.")
        return

    # 2. Missing-value analysis (before cleaning)
    print("\n2. MISSING-VALUE ANALYSIS")
    print("-" * 40)
    missing_before = df.isna().sum().sort_values(ascending=False)
    missing_percent = (df.isna().mean() * 100).sort_values(ascending=False)
    missing_table = pd.DataFrame({
        "missing_count": missing_before,
        "missing_percentage": missing_percent.round(2)
    })
    print(missing_table[missing_table["missing_count"] > 0])
    missing_table.to_csv(REPORT_DIR / "missing_values_before_cleaning.csv")

    missing_plot = missing_table[missing_table["missing_count"] > 0].head(20)
    if not missing_plot.empty:
        plt.figure(figsize=(11, 6))
        sns.barplot(
            x=missing_plot["missing_count"].values,
            y=missing_plot.index,
            color="steelblue"
        )
        plt.title("Missing Values by Column (Top 20)")
        plt.xlabel("Number of missing values")
        plt.ylabel("Column")
        save_plot("01_missing_values.png")

    # 3. Duplicate analysis and removal
    print("\n3. DUPLICATE ANALYSIS")
    print("-" * 40)
    duplicate_count = int(df.duplicated().sum())
    print("Exact duplicate rows found:", duplicate_count)
    df = df.drop_duplicates().copy()
    print("Rows after removing exact duplicates:", len(df))

    # 4. Handle selected missing values
    print("\n4. MISSING-VALUE TREATMENT")
    print("-" * 40)

    # children is numeric: replace missing values with its median
    df["children"] = pd.to_numeric(df["children"], errors="coerce")
    children_median = df["children"].median()
    if pd.isna(children_median):
        children_median = 0
    df["children"] = df["children"].fillna(children_median)

    # country is categorical: keep missingness visible as an Unknown category
    df["country"] = df["country"].fillna("Unknown")

    # In this dataset, blank agent/company values mean no agent/company was recorded.
    # Use 0 as an explicit "not recorded / none" value for these identifier fields.
    for col in ["agent", "company"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Replace impossible negative ADR values with the median of valid ADR values.
    df["adr"] = pd.to_numeric(df["adr"], errors="coerce")
    valid_adr_median = df.loc[df["adr"] >= 0, "adr"].median()
    if pd.isna(valid_adr_median):
        valid_adr_median = 0
    df.loc[df["adr"] < 0, "adr"] = np.nan
    df["adr"] = df["adr"].fillna(valid_adr_median)

    print("Missing values remaining (top columns):")
    print(df.isna().sum().sort_values(ascending=False).head(15))

    # 5. Outlier detection using IQR on ADR
    print("\n5. OUTLIER DETECTION AND TREATMENT")
    print("-" * 40)
    q1 = df["adr"].quantile(0.25)
    q3 = df["adr"].quantile(0.75)
    iqr = q3 - q1
    lower_bound = max(0, q1 - 1.5 * iqr)
    upper_bound = q3 + 1.5 * iqr
    outlier_mask = (df["adr"] < lower_bound) | (df["adr"] > upper_bound)
    outlier_count = int(outlier_mask.sum())
    print(f"ADR Q1: {q1:.2f}")
    print(f"ADR Q3: {q3:.2f}")
    print(f"IQR: {iqr:.2f}")
    print(f"Lower bound: {lower_bound:.2f}")
    print(f"Upper bound: {upper_bound:.2f}")
    print(f"ADR outliers detected: {outlier_count}")

    # Preserve original ADR and create a capped version to reduce extreme influence.
    # This avoids deleting potentially genuine high-price bookings.
    df["adr_capped"] = df["adr"].clip(lower=lower_bound, upper=upper_bound)

    plt.figure(figsize=(10, 5))
    sns.boxplot(
    data=df[["adr", "adr_capped"]],
    orient="h",
    showfliers=False
)
    plt.title("ADR Before and After IQR Capping")
    plt.xlabel("Average Daily Rate")
    save_plot("02_adr_outliers_before_after.png")

    # 6. Feature creation / data processing
    print("\n6. DATA PROCESSING")
    print("-" * 40)
    for col in ["adults", "children", "babies",
                "stays_in_weekend_nights", "stays_in_week_nights"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["total_nights"] = (
        df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    )
    print("Created columns: total_guests, total_nights, adr_capped")

    # 7. Visualizations
    print("\n7. CREATING VISUALIZATIONS")
    print("-" * 40)

    # Hotel type distribution
    plt.figure(figsize=(7, 5))
    order = df["hotel"].value_counts().index
    sns.countplot(data=df, x="hotel", order=order)
    plt.title("Bookings by Hotel Type")
    plt.xlabel("Hotel type")
    plt.ylabel("Number of bookings")
    save_plot("03_hotel_type_distribution.png")

    # Cancellation analysis
    plt.figure(figsize=(7, 5))
    cancel_labels = df["is_canceled"].map({0: "Not Cancelled", 1: "Cancelled"}).fillna("Other")
    sns.countplot(x=cancel_labels, order=["Not Cancelled", "Cancelled"])
    plt.title("Booking Cancellation Analysis")
    plt.xlabel("Booking status")
    plt.ylabel("Number of bookings")
    save_plot("04_booking_cancellation.png")

    # Top 10 countries
    top_countries = df.loc[df["country"] != "Unknown", "country"].value_counts().head(10)
    if not top_countries.empty:
        plt.figure(figsize=(10, 6))
        sns.barplot(x=top_countries.values, y=top_countries.index)
        plt.title("Top 10 Countries by Number of Bookings")
        plt.xlabel("Number of bookings")
        plt.ylabel("Country")
        save_plot("05_top_10_countries.png")

    # ADR distribution using capped values for readability
    plt.figure(figsize=(9, 5))
    sns.histplot(df["adr_capped"], bins=40, kde=True)
    plt.title("Distribution of Average Daily Rate (Capped)")
    plt.xlabel("Average Daily Rate")
    plt.ylabel("Frequency")
    save_plot("06_adr_distribution.png")

    # Monthly arrivals in calendar order
    months = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
    ]
    monthly = df["arrival_date_month"].value_counts().reindex(months).dropna()
    if not monthly.empty:
        plt.figure(figsize=(11, 5))
        sns.barplot(x=monthly.index, y=monthly.values)
        plt.xticks(rotation=35, ha="right")
        plt.title("Bookings by Arrival Month")
        plt.xlabel("Arrival month")
        plt.ylabel("Number of bookings")
        save_plot("07_monthly_booking_trends.png")

    # Correlation heatmap
    numeric_cols = [
        c for c in [
            "lead_time", "is_canceled", "previous_cancellations",
            "booking_changes", "adults", "children", "babies",
            "total_nights", "adr_capped", "total_guests"
        ] if c in df.columns
    ]
    corr = df[numeric_cols].corr(numeric_only=True)
    plt.figure(figsize=(11, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap of Selected Numeric Variables")
    save_plot("08_correlation_heatmap.png")

    # Combined mini-dashboard
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    sns.countplot(data=df, x="hotel", ax=axes[0, 0])
    axes[0, 0].set_title("Bookings by Hotel Type")
    axes[0, 0].tick_params(axis="x", rotation=15)

    sns.countplot(x=cancel_labels, order=["Not Cancelled", "Cancelled"], ax=axes[0, 1])
    axes[0, 1].set_title("Booking Cancellation")

    sns.histplot(df["adr_capped"], bins=35, ax=axes[1, 0], kde=True)
    axes[1, 0].set_title("ADR Distribution (Capped)")

    if not monthly.empty:
        sns.barplot(x=monthly.index, y=monthly.values, ax=axes[1, 1])
        axes[1, 1].set_title("Bookings by Arrival Month")
        axes[1, 1].tick_params(axis="x", rotation=40)
    else:
        axes[1, 1].text(0.5, 0.5, "Monthly data unavailable", ha="center", va="center")
        axes[1, 1].set_axis_off()

    fig.suptitle("Hotel Booking Data - Visualization Dashboard", fontsize=16)
    fig.tight_layout()
    fig.savefig(VIS_DIR / "09_dashboard.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 8. Save cleaned dataset
    df.to_csv(CLEAN_FILE, index=False)
    print("\n8. CLEANED DATASET SAVED")
    print("-" * 40)
    print("Saved to:", CLEAN_FILE)
    print("Cleaned dataset shape:", df.shape)

    # 9. Generate a factual summary file from actual run results
    cancellation_rate = (df["is_canceled"].astype(float).mean() * 100)
    hotel_counts = df["hotel"].value_counts()
    top_hotel = hotel_counts.index[0] if not hotel_counts.empty else "Not available"
    top_month = monthly.idxmax() if not monthly.empty else "Not available"
    top_country = top_countries.index[0] if not top_countries.empty else "Not available"

    summary = f"""DATA CLEANING & VISUALIZATION PROJECT - RUN SUMMARY

Dataset: Hotel Booking Demand
Original rows: {original_rows}
Original columns: {original_columns}
Exact duplicate rows removed: {duplicate_count}
Rows after duplicate removal: {len(df)}
ADR outliers detected by IQR: {outlier_count}
ADR IQR lower bound: {lower_bound:.2f}
ADR IQR upper bound: {upper_bound:.2f}
Final rows: {len(df)}
Final columns: {len(df.columns)}
Remaining missing values: {int(df.isna().sum().sum())}

DATA-DRIVEN FINDINGS
Most frequent hotel type: {top_hotel}
Overall cancellation percentage: {cancellation_rate:.2f}%
Month with the most arrivals: {top_month}
Country with the most bookings (excluding Unknown): {top_country}

NOTES
- Exact duplicate rows were removed.
- Missing children values were replaced with the median.
- Missing country values were labelled Unknown.
- Missing agent/company identifiers were set to 0 to represent no recorded identifier.
- Negative ADR values were treated as invalid and replaced using the median of non-negative ADR values.
- ADR outliers were detected using the IQR rule. Original ADR was preserved and a capped
  adr_capped column was added to reduce the influence of extreme values.
- Review the generated charts and dataset before final submission.
"""
    (REPORT_DIR / "run_summary.txt").write_text(summary, encoding="utf-8")

    print("\n9. PROJECT SUMMARY")
    print("-" * 40)
    print(summary)
    print("\nSUCCESS: Processing completed. Check Dataset, Visualizations, and Report folders.")


if __name__ == "__main__":
    main()
