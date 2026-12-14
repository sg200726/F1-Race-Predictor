import pandas as pd
import os

# Step 1: Locate our dataset folder
data_folder = "data"

# Step 2: Display available CSV files
print("AVAILABLE F1 DATASETS")
print("======================")

for file in os.listdir(data_folder):
    if file.endswith(".csv"):
        print(file)

# Step 3: Load race results
results = pd.read_csv("data/results.csv")

# Step 4: Display first five records
print("\nFIRST FIVE RACE RESULTS")
print("======================")

print(results.head())

# Step 5: Display dataset information
print("\nDATASET INFORMATION")
print("======================")

print("Number of rows:", results.shape[0])
print("Number of columns:", results.shape[1])

# Step 6: Display column names
print("\nCOLUMN NAMES")
print(results.columns.tolist())

# Step 7: Check missing values
print("\nMISSING VALUES")
print(results.isnull().sum())

print("\nDATA EXPLORATION COMPLETED!")