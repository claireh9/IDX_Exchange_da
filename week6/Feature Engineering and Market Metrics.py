import pandas as pd
import os
import numpy as np

# folders
baseFolder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
outputFolder = os.path.join(baseFolder, "outputs")

# Load MLS datasets
sold = pd.read_csv(
    os.path.join(outputFolder, "sold_cleaned.csv"),
    low_memory=False,
    encoding="latin1"
)

listings = pd.read_csv(
    os.path.join(outputFolder, "listings_cleaned.csv"),
    low_memory=False,
    encoding="latin1"
)

#convert date columns to datetime
dateColumns = [
    "CloseDate",
    "PurchaseContractDate",
    "ListingContractDate",
    "ContractStatusChangeDate"]

for col in dateColumns:
    if col in sold.columns:
        sold[col] = pd.to_datetime(
            sold[col],
            errors="coerce")

for col in dateColumns:
    if col in listings.columns:
        listings[col] = pd.to_datetime(
            listings[col],
            errors="coerce")

# Double check the numeric columns are properly typed
numericColumns = [
    "ClosePrice",
    "ListPrice",
    "OriginalListPrice",
    "LivingArea",
    "LotSizeAcres",
    "BedroomsTotal",
    "BathroomsTotalInteger",
    "DaysOnMarket",
    "YearBuilt"
]

for col in numericColumns:
    if col in sold.columns:
        sold[col] = pd.to_numeric(
            sold[col],
            errors="coerce")

    if col in listings.columns:
        listings[col] = pd.to_numeric(
            listings[col],
            errors="coerce" )

# Feature engineering for sold

sold["PriceRatio"] = np.where(
    sold["OriginalListPrice"] > 0,
    sold["ClosePrice"] / sold["OriginalListPrice"],
    np.nan)

sold["CloseToOriginalListRatio"] = np.where(
    sold["OriginalListPrice"] > 0,
    sold["ClosePrice"] / sold["OriginalListPrice"],
    np.nan)

sold["CloseToListRatio"] = np.where(
    sold["ListPrice"] > 0,
    sold["ClosePrice"] / sold["ListPrice"],
    np.nan)

sold["PricePerSqFt"] = np.where(
    sold["LivingArea"] > 0,
    sold["ClosePrice"] / sold["LivingArea"],
    np.nan)

sold["Year"] = sold["CloseDate"].dt.year
sold["Month"] = sold["CloseDate"].dt.month
sold["YrMo"] = sold["CloseDate"].dt.to_period("M").astype(str)

sold["ListingToContractDays"] = (
    sold["PurchaseContractDate"] - sold["ListingContractDate"]).dt.days

sold["ContractToCloseDays"] = (
    sold["CloseDate"] - sold["PurchaseContractDate"]).dt.days

# Feature engineering for listings

listings["Year"] = listings["ListingContractDate"].dt.year
listings["Month"] = listings["ListingContractDate"].dt.month
listings["YrMo"] = listings["ListingContractDate"].dt.to_period("M").astype(str)

listings["ListPricePerSqFt"] = np.where(
    listings["LivingArea"] > 0,
    listings["ListPrice"] / listings["LivingArea"],
    np.nan)

# Sample output table to ensure columns are correctly populated
sampleColumns = [
    "CloseDate",
    "ClosePrice",
    "OriginalListPrice",
    "LivingArea",
    "PriceRatio",
    "CloseToOriginalListRatio",
    "CloseToListRatio",
    "PricePerSqFt",
    "DaysOnMarket",
    "YrMo",
    "ListingToContractDays",
    "ContractToCloseDays"
]

sampleColumns = [col for col in sampleColumns if col in sold.columns]

print("\nSample output table:")
print(sold[sampleColumns].head(10))

print("\nMetric confirmation:")
metrics = [
    "PriceRatio",
    "CloseToOriginalListRatio",
    "CloseToListRatio",
    "PricePerSqFt",
    "Year",
    "Month",
    "YrMo",
    "ListingToContractDays",
    "ContractToCloseDays"
]

for metric in metrics:
    print(metric, ":", sold[metric].notna().sum(), "records populated")

# Segment Analysis
# 1. Segment by PropertyType and PropertySubType
propertySummary = sold.groupby(
    ["PropertyType", "PropertySubType"],
    dropna=False
).agg(
    homes_sold=("ClosePrice", "count"),
    median_close_price=("ClosePrice", "median"),
    avg_close_price=("ClosePrice", "mean"),
    median_price_per_sqft=("PricePerSqFt", "median"),
    avg_days_on_market=("DaysOnMarket", "mean"),
    median_close_to_original_ratio=("CloseToOriginalListRatio", "median")
).reset_index()

propertySummary = propertySummary.sort_values(
    "homes_sold",
    ascending=False
)

print("\nProperty Type / Subtype Summary:")
print(propertySummary.head(10))

# 2. Segment by CountyOrParish and MLSAreaMajor
locationSummary = sold.groupby(
    ["CountyOrParish", "MLSAreaMajor"],
    dropna=False
).agg(
    homes_sold=("ClosePrice", "count"),
    median_close_price=("ClosePrice", "median"),
    avg_close_price=("ClosePrice", "mean"),
    median_price_per_sqft=("PricePerSqFt", "median"),
    avg_days_on_market=("DaysOnMarket", "mean"),
    median_close_to_original_ratio=("CloseToOriginalListRatio", "median")
).reset_index()

locationSummary = locationSummary.sort_values(
    "homes_sold",
    ascending=False
)

print("\nCounty / MLS Area Summary:")
print(locationSummary.head(10))

# 3. Segment by ListOfficeName and BuyerOfficeName
officeSummary = sold.groupby(
    ["ListOfficeName", "BuyerOfficeName"],
    dropna=False
).agg(
    homes_sold=("ClosePrice", "count"),
    total_sales_volume=("ClosePrice", "sum"),
    median_close_price=("ClosePrice", "median"),
    avg_close_price=("ClosePrice", "mean"),
    median_price_per_sqft=("PricePerSqFt", "median"),
    avg_days_on_market=("DaysOnMarket", "mean")
).reset_index()

officeSummary = officeSummary.sort_values(
    "total_sales_volume",
    ascending=False
)

print("\nListing Office / Buyer Office Summary:")
print(officeSummary.head(10))


sold.to_csv(
    os.path.join(outputFolder, "sold_week6_metrics.csv"),
    index=False
)

# Save summary tables
propertySummary.to_csv(
    os.path.join(outputFolder, "property_summary_week6.csv"),
    index=False
)

locationSummary.to_csv(
    os.path.join(outputFolder, "location_summary_week6.csv"),
    index=False
)

officeSummary.to_csv(
    os.path.join(outputFolder, "office_summary_week6.csv"),
    index=False
)
