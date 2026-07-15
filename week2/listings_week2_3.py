import pandas as pd
import os
import matplotlib.pyplot as plt

# folders
baseFolder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
outputFolder = os.path.join(baseFolder, "outputs")
weekFolder = os.path.dirname(os.path.abspath(__file__))
graphFolder = os.path.join(weekFolder, "graphs_listings")

os.makedirs(graphFolder, exist_ok=True)

# read listings data
listingsPath = os.path.join(outputFolder, "listings.csv")
listings = pd.read_csv(listingsPath, low_memory=False, encoding="latin1")

# numeric fields to check
numeric_fields = [
    "ClosePrice", "ListPrice", "OriginalListPrice", "LivingArea",
    "LotSizeAcres", "BedroomsTotal", "BathroomsTotalInteger",
    "DaysOnMarket", "YearBuilt"
]

numeric_fields = [col for col in numeric_fields if col in listings.columns]

for col in numeric_fields:
    listings[col] = pd.to_numeric(listings[col], errors="coerce")

# confirm Residential filter
rows_before = len(listings)
listings = listings[listings["PropertyType"] == "Residential"]
rows_after = len(listings)

# missing value summary
missing_summary = pd.DataFrame({
    "missing_count": listings.isnull().sum(),
    "missing_percent": (listings.isnull().mean() * 100).round(2)
}).sort_values("missing_percent", ascending=False)

high_missing = missing_summary[missing_summary["missing_percent"] > 90]

# numeric summary
numeric_summary = listings[numeric_fields].describe(
    percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]
)

# save text report
reportPath = os.path.join(weekFolder, "listings_validation_summary.txt")

with open(reportPath, "w") as report:
    report.write("LISTINGS DATASET VALIDATION SUMMARY\n\n")

    report.write("Rows and columns:\n")
    report.write(str(listings.shape) + "\n\n")

    report.write("Data types:\n")
    report.write(str(listings.dtypes) + "\n\n")

    report.write("PropertyType values:\n")
    report.write(str(listings["PropertyType"].value_counts(dropna=False)) + "\n\n")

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
    data = listings[col].dropna()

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


#drop columns with more than 90% missing values
cols_to_drop = high_missing.index.tolist()

listings_filtered = listings.drop(columns=cols_to_drop)

filteredPath = os.path.join(outputFolder, "listings_filtered.csv")
listings_filtered.to_csv(filteredPath, index=False)

print("Dropped columns:")
print(cols_to_drop)