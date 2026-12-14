import pandas as pd

print("F1 DATA CLEANING STARTED!")

# Load race results
results = pd.read_csv("data/results.csv")

# Display original dataset information
print("Original dataset shape:", results.shape)

print("\nFirst five rows:")
print(results.head())

# Remove duplicate rows
results = results.drop_duplicates()

# Check missing values
print("\nMissing values:")
print(results.isnull().sum())

# Save cleaned dataset
results.to_csv("data/cleaned_results.csv", index=False)

print("\nData cleaning completed!")
print("Cleaned dataset shape:", results.shape)