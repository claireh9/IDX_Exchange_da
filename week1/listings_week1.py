import pandas as pd
import glob
import os

# main project folder
baseFolder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# data and output folders
csvFolder = os.path.join(baseFolder, "csv")
outputFolder = os.path.join(baseFolder, "outputs")

os.makedirs(outputFolder, exist_ok=True)

# find all listing files
listingFiles = sorted(glob.glob(os.path.join(csvFolder, "CRMLSListing*.csv")))

print("Looking in folder:", csvFolder)
print("Number of listing files:", len(listingFiles))

# combine listing files
listing_data = []

for file in listingFiles:
    print("Reading:", file)
    df = pd.read_csv(file, low_memory=False, encoding="cp1252")
    print(file, len(df))
    listing_data.append(df)

listings = pd.concat(listing_data, ignore_index=True)

print("Listing rows after combining:", len(listings))

# filter to Residential only
print("Listing rows before Residential filter:", len(listings))
listings = listings[listings["PropertyType"] == "Residential"]
print("Listing rows after Residential filter:", len(listings))

# save as the main listings CSV
listings.to_csv(os.path.join(outputFolder, "listings.csv"), index=False)

print("Done. Saved outputs/listings.csv")