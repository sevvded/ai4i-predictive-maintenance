import os
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/ai4i2020.csv")
os.makedirs("figures", exist_ok=True)   # create folder for the plots

# check the target balance
print("Failure counts:")
print(df["Machine failure"].value_counts())
print("\nFailure percentages:")
print(df["Machine failure"].value_counts(normalize=True) * 100)

# statistics summary
numeric_cols = ["Air temperature [K]", "Process temperature [K]",
                "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
print("\nSummary statistics:")
print(df[numeric_cols].describe())

# failure rate depending on the product type
print("\nFailure rate by Type:")
# sum is the num of failures, mean is failure fraction
print(df.groupby("Type")["Machine failure"].agg(["count", "sum", "mean"]))

# checking for leakage
failure_types = ["TWF", "HDF", "PWF", "OSF", "RNF"]
any_type = df[failure_types].sum(axis=1) > 0      # checks if there is a failure in any column
print("\nMachine failure vs. 'any failure-type column is 1':")
print(pd.crosstab(df["Machine failure"], any_type))     # draws a confusion matrix

# plotting

# bar chart for class balance
df["Machine failure"].value_counts().plot(kind="bar")
plt.title("Class balance (0 = no failure, 1 = failure)")
plt.xlabel("Machine failure")
plt.ylabel("Number of rows")
plt.xticks(rotation=0)
plt.savefig("figures/class_balance.png", dpi=150, bbox_inches="tight")
plt.show()

# boxplot : each sensor is split by failure or no failure
fig, axes = plt.subplots(1, 5, figsize=(20, 4))
for ax, col in zip(axes, numeric_cols):
    df.boxplot(column=col, by="Machine failure", ax=ax)
    ax.set_title(col)
    ax.set_xlabel("Machine failure")
plt.suptitle("")
plt.tight_layout()
plt.savefig("figures/sensors_by_failure.png", dpi=150, bbox_inches="tight")
plt.show()