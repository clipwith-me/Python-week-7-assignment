# -------------------------------------------
# 📘 Task 1: Load and Explore the Dataset
# -------------------------------------------

# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load the Iris dataset
iris = load_iris()

# Convert to a pandas DataFrame
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df["species"] = iris.target
df["species"] = df["species"].map({0: "setosa", 1: "versicolor", 2: "virginica"})

# Display first few rows
print("🔹 First 5 rows of the dataset:")
print(df.head())

# Check structure, datatypes, and missing values
print("\n🔹 Dataset Info:")
print(df.info())

print("\n🔹 Missing Values:")
print(df.isnull().sum())

# No missing values in the Iris dataset, but here’s how you would handle them if there were:
# df = df.dropna()  # or df.fillna(value, inplace=True)

# -------------------------------------------
# 📊 Task 2: Basic Data Analysis
# -------------------------------------------

# Summary statistics
print("\n🔹 Summary Statistics:")
print(df.describe())

# Group by species and find mean of numeric columns
grouped = df.groupby("species").mean()
print("\n🔹 Mean values per species:")
print(grouped)

# Observations
print("\n🔍 Observations:")
print("Virginica flowers tend to have the longest petals and sepals,")
print("while Setosa flowers have the shortest measurements overall.")

# -------------------------------------------
# 🎨 Task 3: Data Visualization
# -------------------------------------------

# Set plot style
sns.set(style="whitegrid")

# 1️⃣ Line Chart (not time-series in Iris, but we can simulate index trend)
plt.figure(figsize=(8, 5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length")
plt.title("Line Chart: Sepal Length Trend")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2️⃣ Bar Chart - average petal length per species
plt.figure(figsize=(8, 5))
sns.barplot(x="species", y="petal length (cm)", data=df, palette="Set2")
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3️⃣ Histogram - distribution of sepal length
plt.figure(figsize=(8, 5))
plt.hist(df["sepal length (cm)"], bins=10, color="skyblue", edgecolor="black")
plt.title("Histogram: Distribution of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4️⃣ Scatter Plot - Sepal Length vs Petal Length
plt.figure(figsize=(8, 5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df, s=80)
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

# -------------------------------------------
# 🧾 Task 4: Findings / Observations
# -------------------------------------------
print("\n📈 Final Findings:")
print("""
1. Setosa species have noticeably smaller petal and sepal sizes.
2. Versicolor and Virginica are more similar but Virginica is larger overall.
3. The dataset is clean with no missing data.
4. The scatter plot shows clear clusters separating the species visually.
""")
