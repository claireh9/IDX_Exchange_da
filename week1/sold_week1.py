import pandas as pd
import glob
import os

# main project folder
baseFolder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# data and output folders
csvFolder = os.path.join(baseFolder, "csv")
outputFolder = os.path.join(baseFolder, "outputs")

os.makedirs(outputFolder, exist_ok=True)

# find all sold files
soldFiles = sorted(glob.glob(os.path.join(csvFolder, "CRMLSSold*.csv")))

print("Looking in folder:", csvFolder)
print("Number of sold files:", len(soldFiles))

# combine sold files
sold_data = []

for file in soldFiles:
    print("Reading:", file)
    df = pd.read_csv(file, low_memory=False, encoding="latin1")
    print(file, len(df))
    sold_data.append(df)

sold = pd.concat(sold_data, ignore_index=True)

print("Sold rows after combining:", len(sold))

# filter to Residential only
print("Sold rows before Residential filter:", len(sold))
sold = sold[sold["PropertyType"] == "Residential"]
print("Sold rows after Residential filter:", len(sold))

# save as the main sold CSV
sold.to_csv(os.path.join(outputFolder, "sold.csv"), index=False)

print("Done. Saved outputs/sold.csv")