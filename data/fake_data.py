import pandas as pd
import re

# Load the original fake news dataset
df = pd.read_csv("fake.csv", low_memory=False)

print("Original shape:", df.shape)

# Keep only the useful columns
df = df[["title", "text"]]

# Remove rows with missing title or text
df = df.dropna(subset=["title", "text"])

# Remove duplicate rows
df = df.drop_duplicates()

# Convert title and text to string
df["title"] = df["title"].astype(str)
df["text"] = df["text"].astype(str)

# Convert to lowercase
df["title"] = df["title"].str.lower()
df["text"] = df["text"].str.lower()

# Remove special characters and punctuation
df["title"] = df["title"].apply(
    lambda x: re.sub(r"[^a-zA-Z0-9\s]", "", x)
)

df["text"] = df["text"].apply(
    lambda x: re.sub(r"[^a-zA-Z0-9\s]", "", x)
)

# Remove extra spaces
df["title"] = df["title"].str.replace(r"\s+", " ", regex=True).str.strip()
df["text"] = df["text"].str.replace(r"\s+", " ", regex=True).str.strip()

# Remove empty rows
df = df[(df["title"] != "") & (df["text"] != "")]

# Add label
# 0 = Fake News
df["label"] = 0

# Save cleaned dataset
df.to_csv("clean_fake.csv", index=False)

# Display results
print("\nCleaning completed!")

print("\nCleaned shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nDuplicate rows after cleaning:")
print(df.duplicated().sum())

print("\nMissing values:")
print(df.isnull().sum())

print("\nLabel values:")
print(df["label"].value_counts())

print("\nFirst 5 cleaned rows:")
print(df.head())