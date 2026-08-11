import pandas as pd
import numpy as np
import glob

# Auto-find the CSV file, whatever it is named
csv_files = [f for f in glob.glob("*.csv") if "clean" not in f.lower()]
print("Found CSV files:", csv_files)

if not csv_files:
    print("ERROR: No raw CSV file found in this folder!")
else:
    src = csv_files[0]
    print("Using:", src)
    df = pd.read_csv(src)

    if "society" in df.columns:
        df = df.drop(columns=["society"])
    if "availability" in df.columns:
        df = df.drop(columns=["availability"])

    df["bhk"] = df["size"].apply(lambda x: int(str(x).split(" ")[0]) if pd.notnull(x) else np.nan)
    df = df.drop(columns=["size"])

    def convert_sqft(x):
        try:
            return float(x)
        except:
            tokens = str(x).split("-")
            if len(tokens) == 2:
                return (float(tokens[0]) + float(tokens[1])) / 2
            return np.nan

    df["total_sqft"] = df["total_sqft"].apply(convert_sqft)
    df = df.dropna(subset=["total_sqft"])
    df["bath"] = df["bath"].fillna(df["bath"].median())
    df["balcony"] = df["balcony"].fillna(df["balcony"].median())
    df = df.dropna(subset=["bhk", "location"])

    df["location"] = df["location"].apply(lambda x: x.strip())
    location_counts = df["location"].value_counts()
    rare_locations = location_counts[location_counts <= 10].index
    df["location"] = df["location"].apply(lambda x: "other" if x in rare_locations else x)

    df["sqft_per_bhk"] = df["total_sqft"] / df["bhk"]
    df = df[df["sqft_per_bhk"] >= 300]
    df = df.drop(columns=["sqft_per_bhk"])

    df.to_csv("Bengaluru_House_Data_clean.csv", index=False)
    print("SAVED cleaned CSV with", len(df), "rows")
    print("Columns:", df.columns.tolist())
