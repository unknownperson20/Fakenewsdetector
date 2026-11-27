# Import libraries
# Name: Aaryan Rathour
# Roll.no. : GF202573662
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing

# Load California Housing dataset
data = fetch_california_housing(as_frame=True)
df = data.frame

# Display first 5 rows
print(df.head())

# Numerical features
numerical_features = df.select_dtypes(include='number').columns

# Histograms
df[numerical_features].hist(figsize=(14, 10), bins=30)
plt.title("Histograms of Numerical Features")
plt.suptitle("Name: Aaryan Rathour")
plt.suptitle("Rollno: GF202573662")
plt.tight_layout()
plt.show()

# Box plots 
fig, axes = plt.subplots(2, 4, figsize=(14, 8))

for ax, column in zip(axes.flatten(), numerical_features):
    ax.boxplot(df[column])
    ax.set_title(column)
    ax.set_ylabel("Values")

plt.suptitle("Box Plots of Numerical Features")
plt.tight_layout()
plt.show()

# Outlier detection using IQR
for column in numerical_features:
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    
    outliers = df[(df[column] < lower) | (df[column] > upper)]
    
    print(column, "→ Outliers:", len(outliers))