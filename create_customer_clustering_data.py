import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("customer_clustering_data.csv")

print("First ten customers:")
print(data.head(10))

print("\nDataset shape:", data.shape)

print("\nData types:")
print(data.dtypes)

print("\nMissing values:")
print(data.isna().sum())

print("\nDuplicate rows:", data.duplicated().sum())


numerical_features = [
    "Age",
    "Annual_Income",
    "Spending_Score"
]

print("\nSummary statistics:")
print(
    data[numerical_features].agg(
        ["mean", "median", "min", "max"]
    ).round(2)
)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for axis, feature in zip(axes, numerical_features):
    axis.hist(
        data[feature],
        bins=15,
        color="steelblue",
        edgecolor="black"
    )
    axis.set_title(f"{feature} Distribution")
    axis.set_xlabel(feature)
    axis.set_ylabel("Number of Customers")

plt.tight_layout()
plt.show()

plt.figure(figsize=(7, 5))
plt.scatter(
    data["Annual_Income"],
    data["Spending_Score"],
    color="darkorange",
    alpha=0.7
)

plt.title("Annual Income vs Spending Score")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.grid(True)
plt.tight_layout()
plt.show()