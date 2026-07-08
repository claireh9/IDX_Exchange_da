import pandas as pd
import os
import matplotlib.pyplot as plt

# folders
baseFolder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
outputFolder = os.path.join(baseFolder, "outputs")
weekFolder = os.path.dirname(os.path.abspath(__file__))
graphFolder = os.path.join(weekFolder, "graphs_sold")

os.makedirs(graphFolder, exist_ok=True)

# read sold data
soldPath = os.path.join(outputFolder, "sold.csv")
sold = pd.read_csv(soldPath, low_memory=False, encoding="latin1")

# numeric fields to check
numeric_fields = [
    "ClosePrice", "ListPrice", "OriginalListPrice", "LivingArea",
    "LotSizeAcres", "BedroomsTotal", "BathroomsTotalInteger",
    "DaysOnMarket", "YearBuilt"
]

numeric_fields = [col for col in numeric_fields if col in sold.columns]

for col in numeric_fields:
    sold[col] = pd.to_numeric(sold[col], errors="coerce")

# confirm Residential filter
rows_before = len(sold)
sold = sold[sold["PropertyType"] == "Residential"]
rows_after = len(sold)

# missing value summary
missing_summary = pd.DataFrame({
    "missing_count": sold.isnull().sum(),
    "missing_percent": (sold.isnull().mean() * 100).round(2)
}).sort_values("missing_percent", ascending=False)

high_missing = missing_summary[missing_summary["missing_percent"] > 90]

# numeric summary
numeric_summary = sold[numeric_fields].describe(
    percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]
)

# save text report
reportPath = os.path.join(weekFolder, "sold_validation_summary.txt")

with open(reportPath, "w") as report:
    report.write("SOLD DATASET VALIDATION SUMMARY\n\n")

    report.write("Rows and columns:\n")
    report.write(str(sold.shape) + "\n\n")

    report.write("Data types:\n")
    report.write(str(sold.dtypes) + "\n\n")

    report.write("PropertyType values:\n")
    report.write(str(sold["PropertyType"].value_counts(dropna=False)) + "\n\n")

    report.write("Residential filter check:\n")
    report.write(f"Rows before filter: {rows_before}\n")
    report.write(f"Rows after filter: {rows_after}\n\n")

    report.write("Missing value summary:\n")
    report.write(str(missing_summary) + "\n\n")

    report.write("Columns with more than 90% missing:\n")
    report.write(str(high_missing) + "\n\n")

    report.write("Numeric summary:\n")
    report.write(str(numeric_summary) + "\n")

# save graphs
for col in numeric_fields:
    data = sold[col].dropna()

    if len(data) == 0:
        continue

    plt.figure()
    plt.hist(data, bins=40)
    plt.title(f"Histogram of {col}")
    plt.xlabel(col)
    plt.ylabel("Count")
    plt.savefig(os.path.join(graphFolder, f"{col}_histogram.png"))
    plt.close()

    plt.figure()
    plt.boxplot(data)
    plt.title(f"Boxplot of {col}")
    plt.ylabel(col)

    plt.savefig(os.path.join(graphFolder, f"{col}_boxplot.png"))
    plt.close()



# Drop columns with more than 90% missing values
cols_to_drop = high_missing.index.tolist()

sold_filtered = sold.drop(columns=cols_to_drop)

filteredPath = os.path.join(outputFolder, "sold_filtered.csv")
sold_filtered.to_csv(filteredPath, index=False)

print("Dropped columns:")
print(cols_to_drop)
