import pandas as pd
import os

# folders
baseFolder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
outputFolder = os.path.join(baseFolder, "outputs")

# Load MLS datasets
sold = pd.read_csv(
    os.path.join(outputFolder, "sold_with_rates.csv"),
    low_memory=False,
    encoding="latin1"
)

listings = pd.read_csv(
    os.path.join(outputFolder, "listings_with_rates.csv"),
    low_memory=False,
    encoding="latin1"
)

#check the data types
soldBefore = len(sold)
listingsBefore = len(listings)

print(sold.dtypes)
print(listings.dtypes)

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

#Remove or flag invalid numeric values
#sold
sold["invalid_closeprice_flag"] = sold["ClosePrice"] <= 0

sold["invalid_livingarea_flag"] = sold["LivingArea"] <= 0

sold["invalid_dom_flag"] = sold["DaysOnMarket"] < 0

sold["invalid_bedroom_flag"] = sold["BedroomsTotal"] < 0

sold["invalid_bathroom_flag"] = (
    sold["BathroomsTotalInteger"] < 0)

#listings
listings["invalid_listprice_flag"] = listings["ListPrice"] <= 0

listings["invalid_livingarea_flag"] = listings["LivingArea"] <= 0

listings["invalid_dom_flag"] = listings["DaysOnMarket"] < 0

listings["invalid_bedroom_flag"] = listings["BedroomsTotal"] < 0

listings["invalid_bathroom_flag"] = (
    listings["BathroomsTotalInteger"] < 0)

# Date consistency checks
# Listing date should occur before purchase date,
# and purchase date should occur before closing date.

sold["listing_after_close_flag"] = (
    sold["ListingContractDate"] >
    sold["CloseDate"])

sold["purchase_after_close_flag"] = (
    sold["PurchaseContractDate"] >
    sold["CloseDate"])

sold["negative_timeline_flag"] = (
    sold["PurchaseContractDate"] <
    sold["ListingContractDate"])

# Geographic quality checks
for df in [sold, listings]:
    # Missing coordinates
    df["missing_coordinates_flag"] = df[["Latitude", "Longitude"]].isna().any(axis=1)
    # Sentinel values
    df["zero_coordinates_flag"] = (df[["Latitude", "Longitude"]] == 0).any(axis=1)
    # California longitude should be negative
    df["longitude_error_flag"] = df["Longitude"] > 0
    # Approximate California coordinate boundaries
    df["out_of_state_flag"] = (
        (df["Latitude"] < 32.5) |
        (df["Latitude"] > 42.0) |
        (df["Longitude"] < -124.5) |
        (df["Longitude"] > -114.0)
    )

#Missing values summary
print("\nTop missing columns in sold:")
print(sold.isnull().mean().sort_values(ascending=False).head(10))

print("\nTop missing columns in listings:")
print(listings.isnull().mean().sort_values(ascending=False).head(10))

# Quality flag summary
for name, df in [("SOLD", sold), ("LISTINGS", listings)]:
    print(f"\n===== {name} FLAG SUMMARY =====")
    print(df[[col for col in df.columns if "flag" in col]].sum())

# Final row counts
print(f"\nFinal rows - Sold: {len(sold)}, Listings: {len(listings)}")
print(f"Rows removed - Sold: {soldBefore-len(sold)}, Listings: {listingsBefore-len(listings)}")

# Save cleaned datasets
sold.to_csv(os.path.join(outputFolder, "sold_cleaned.csv"), index=False)
listings.to_csv(os.path.join(outputFolder, "listings_cleaned.csv"), index=False)




