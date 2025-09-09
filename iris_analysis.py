"""
Assignment: Analyzing Data with Pandas and Visualizing Results with Matplotlib
Description:
This script loads the Iris dataset using sklearn, performs data exploration,
basic analysis, and creates visualizations using pandas, matplotlib, and seaborn.
"""

# Imports
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Task 1: Load and Explore Dataset
try:
    # Load iris dataset
    iris = load_iris(as_frame=True)
    df = iris.frame
    df["species"] = df["target"].map(dict(enumerate(iris.target_names)))

    print("First 5 rows of dataset:")
    print(df.head(), "\n")

    print("Dataset Info:")
    print(df.info(), "\n")

    print("Missing values:")
    print(df.isnull().sum(), "\n")

    # Clean dataset (no missing values in Iris, but just in case)
    df = df.dropna()

except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()

# Task 2: Basic Data Analysis
print("Basic Statistics:")
print(df.describe(), "\n")

print("Mean of numerical columns grouped by species:")
group_means = df.groupby("species").mean(numeric_only=True)
print(group_means, "\n")

# Observations
print("Observations:")
print("- Setosa flowers generally have the smallest petal dimensions.")
print("- Virginica species tend to have the largest sepal and petal sizes.")
print("- Versicolor lies between Setosa and Virginica in most measurements.\n")

# Task 3: Data Visualization

# 1. Line Chart (petal length trend across dataset index)
plt.figure(figsize=(8, 5))
plt.plot(df.index, df["petal length (cm)"], label="Petal Length", color="blue")
plt.title("Line Chart: Petal Length Trend")
plt.xlabel("Index")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.grid(True)
plt.show()

# 2. Bar Chart (average petal length per species)
plt.figure(figsize=(8, 5))
group_means["petal length (cm)"].plot(kind="bar", color=["skyblue", "lightgreen", "salmon"])
plt.title("Average Petal Length by Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram (distribution of sepal length)
plt.figure(figsize=(8, 5))
plt.hist(df["sepal length (cm)"], bins=15, color="orange", edgecolor="black")
plt.title("Histogram: Sepal Length Distribution")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot (sepal length vs. petal length)
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="sepal length (cm)", y="petal length (cm)", 
                hue="species", style="species", s=80)
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
