import pandas as pd

# Load cleaned datasets
fake = pd.read_csv("clean_fake.csv")
true = pd.read_csv("clean_true.csv")

# Combine both datasets
df = pd.concat([fake, true], ignore_index=True)

# Shuffle the dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save final dataset
df.to_csv("final_dataset.csv", index=False)

# Display results
print("Dataset combined successfully!")
print("Total rows:", len(df))
print("Columns:", df.columns.tolist())
print("\nLabel distribution:")
print(df["label"].value_counts())
print("\nFirst 5 rows:")
print(df.head())