import pandas as pd
import re

# Load original TRUE dataset
df = pd.read_csv("true.csv")

print("Original dataset shape:")
print(df.shape)

print("\nOriginal columns:")
print(df.columns.tolist())

# Check missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Remove rows with missing title or text
df = df.dropna(subset=["title", "text"])

# Remove duplicate rows
print("\nDuplicates before cleaning:")
print(df.duplicated().sum())

df = df.drop_duplicates()

print("Duplicates after cleaning:")
print(df.duplicated().sum())


# Function to clean text
def clean_text(text):
    text = str(text)
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)
    
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text)
    
    # Remove spaces at beginning and end
    text = text.strip()
    
    return text


# Clean title and text
df["title"] = df["title"].apply(clean_text)
df["text"] = df["text"].apply(clean_text)

# Remove empty articles
df = df[df["text"].str.strip() != ""]

# IMPORTANT: TRUE/REAL news = 1
df["label"] = 1

# Keep only required columns
df = df[["title", "text", "label"]]

# Save cleaned dataset
df.to_csv("clean_true.csv", index=False)

print("\nCleaning completed!")
print("Cleaned dataset shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nDuplicate rows after cleaning:")
print(df.duplicated().sum())

print("\nLabel values:")
print(df["label"].value_counts())

print("\nUnique labels:")
print(df["label"].unique())

print("\nFirst 5 cleaned rows:")
print(df.head())