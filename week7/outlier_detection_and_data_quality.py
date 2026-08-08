import pandas as pd
import os
import numpy as np


# folders
baseFolder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
outputFolder = os.path.join(baseFolder, "outputs")
week7Folder = os.path.join(baseFolder, "week7")

# Load MLS datasets
sold = pd.read_csv(
    os.path.join(outputFolder, "sold_week6_metrics.csv"),
    low_memory=False,
    encoding="latin1"
)

listings = pd.read_csv(
    os.path.join(outputFolder, "listings_week6_metrics.csv"),
    low_memory=False,
    encoding="latin1"
)

print("Sold dataset columns:" )
print(sold.columns)
print("Listings dataset columns:" )
print(listings.columns)
print("Original sold rows:", len(sold))
print("Original listings rows:", len(listings))

#Columns selected for iqr filtration because they directly affect Tableau market trend analysis and can distort averages if extreme.
soldIqrColumns = ["ClosePrice","LivingArea", "DaysOnMarket","PricePerSqFt",
    "CloseToListRatio", "CloseToOriginalListRatio"]

listingIqrColumns = ["ListPrice","LivingArea",  "DaysOnMarket", "ListPricePerSqFt"]

def addIqrFlags(df, columns):

    for col in columns:
        if col in df.columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1

            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            flagName = col + "_iqr_outlier_flag"

            df[flagName] = (df[col] < lower) | (df[col] > upper)
            print(col, "outliers:", df[flagName].sum())

    return df

soldFlagged=addIqrFlags(sold,soldIqrColumns)
listingsFlagged=addIqrFlags(listings,listingIqrColumns)

soldFlagged.to_csv(os.path.join(outputFolder, "sold_week7_Flagged.csv"),
    index=False)


listingsFlagged.to_csv(os.path.join(outputFolder, "listings_week7_Flagged.csv"),
    index=False)

# Filter out rows with any outlier flag
soldFilterColumns = [
    "ClosePrice_iqr_outlier_flag",
    "LivingArea_iqr_outlier_flag",
    "DaysOnMarket_iqr_outlier_flag"]

listingFilterColumns = [
    "ListPrice_iqr_outlier_flag",
    "LivingArea_iqr_outlier_flag",
    "DaysOnMarket_iqr_outlier_flag"]

soldClean = soldFlagged[soldFlagged[soldFilterColumns].sum(axis=1) == 0].copy()

listingsClean = listingsFlagged[listingsFlagged[listingFilterColumns].sum(axis=1) == 0].copy()

soldClean.to_csv(os.path.join(outputFolder, "sold_week7_cleaned.csv"),
    index=False)


listingsClean.to_csv(os.path.join(outputFolder, "listings_week7_cleaned.csv"),
    index=False)

# Before and after comparison using the same IQR column lists
comparisonRows = []

for datasetName, beforeDf, afterDf, iqrCols in [
    ("sold", soldFlagged, soldClean, soldIqrColumns),
    ("listings", listingsFlagged, listingsClean, listingIqrColumns)]:
    row = {"dataset": datasetName, "rows_before": len(beforeDf),
        "rows_after": len(afterDf), "rows_removed": len(beforeDf) - len(afterDf) }

    for col in iqrCols:
        if col in beforeDf.columns and col in afterDf.columns:
            row[col + "_median_before"] = beforeDf[col].median()
            row[col + "_median_after"] = afterDf[col].median()

    comparisonRows.append(row)

comparison = pd.DataFrame(comparisonRows)

comparison.to_csv(
    os.path.join(week7Folder, "week7_outlier_comparison.csv"),
    index=False
)

print("\nComparison summary:")
print(comparison)

print("Sold rows after filtering:", len(soldClean))
print("Sold rows removed:", len(soldFlagged) - len(soldClean))
print("Sold percent removed:", round((len(soldFlagged) - len(soldClean)) / len(soldFlagged) * 100, 2), "%")

print("Listings rows after filtering:", len(listingsClean))
print("Listings rows removed:", len(listingsFlagged) - len(listingsClean))
print("Listings percent removed:", round((len(listingsFlagged) - len(listingsClean)) / len(listingsFlagged) * 100, 2), "%")