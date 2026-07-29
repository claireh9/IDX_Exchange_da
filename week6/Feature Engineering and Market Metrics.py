import pandas as pd
import os
import numpy as np
import geopandas as gpd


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


schoolDistricts = gpd.read_file("school_districts.geojson")
print("\nSchool district file loaded:")
print(schoolDistricts.columns)
print("School district rows:", len(schoolDistricts))
schoolDistricts = schoolDistricts.to_crs("EPSG:4326")

def addSchoolDistrict(df, schoolDistricts):

    dfGeo = df.dropna(
        subset=["Latitude", "Longitude"]
    ).copy()

    dfGeo = gpd.GeoDataFrame(
        dfGeo,
        geometry=gpd.points_from_xy(
            dfGeo["Longitude"],
            dfGeo["Latitude"]
        ),
        crs="EPSG:4326"
    )

    dfGeo = gpd.sjoin(
        dfGeo,
        schoolDistricts[["DistrictName", "geometry"]],
        how="left",
        predicate="within"
    )

    df["SchoolDistrict"] = pd.Series(dtype="string")

    df.loc[
        dfGeo.index,
        "SchoolDistrict"
    ] = dfGeo["DistrictName"].values

    return df

# Add school district to both datasets
sold = addSchoolDistrict(sold, schoolDistricts)

listings = addSchoolDistrict( listings,schoolDistricts)


print("\nSold school district:")
print(sold["SchoolDistrict"].value_counts(dropna=False).head())


print("\nListings school district:")
print(listings["SchoolDistrict"].value_counts(dropna=False).head())

schoolSummary = sold.groupby(
    "SchoolDistrict",
    dropna=False).agg(
    homes_sold=("ClosePrice", "count"),
    median_close_price=("ClosePrice", "median"),
    median_price_per_sqft=("PricePerSqFt", "median"),
    avg_days_on_market=("DaysOnMarket", "mean")
).reset_index()

schoolSummary = schoolSummary.sort_values(
    "homes_sold",
    ascending=False)


print(schoolSummary.head(10))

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
    "ContractToCloseDays",
    "SchoolDistrict"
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
    "ContractToCloseDays",
    "SchoolDistrict"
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


#saving all of the updated datasets and summaries
sold.to_csv(os.path.join(outputFolder, "sold_week6_metrics.csv"),
    index=False)


listings.to_csv(os.path.join(outputFolder, "listings_week6_metrics.csv"),
    index=False)

# Save summary tables
propertySummary.to_csv(os.path.join(outputFolder, "property_summary_week6.csv"),
    index=False)

locationSummary.to_csv( os.path.join(outputFolder, "location_summary_week6.csv"),
    index=False)

officeSummary.to_csv(os.path.join(outputFolder, "office_summary_week6.csv"),
    index=False)

schoolSummary.to_csv(os.path.join(outputFolder, "school_summary_week6.csv"),
    index=False)
