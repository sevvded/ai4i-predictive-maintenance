import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, accuracy_score, precision_recall_curve,
                             average_precision_score, ConfusionMatrixDisplay)
from data_prep import load_and_split, SEED

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()
raw = pd.read_csv("data/ai4i2020.csv")
test_raw = raw.loc[X_test.index]        # original, un-scaled rows of the test set

# Failure probabilities of each model on the test set
rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED).fit(X_train, y_train)

probs = {
    "Random Forest": rf.predict_proba(X_test)[:, 1],
    "MLP-A": np.load("results/mlp_a_test_prob.npy"),
    "MLP-B": np.load("results/mlp_b_test_prob.npy"),
}
# Each model outputs a failure probability per machine.

y = y_test.values

# A prediction of "failure" means the probability is above 0.5.
preds = {m: (p > 0.5).astype(int) for m, p in probs.items()}

# Making a comparison table
rows = []
for m, pred in preds.items():
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    rows.append({"Model": m, "Caught (TP)": tp, "Missed (FN)": fn,
                 "False alarms (FP)": fp, "TN": tn,
                 "Precision": precision_score(y, pred),
                 "Recall": recall_score(y, pred),
                 "Macro-F1": f1_score(y, pred, average="macro"),
                 "Accuracy": accuracy_score(y, pred),
                 "Avg. precision": average_precision_score(y, probs[m])})
table = pd.DataFrame(rows).round(3)
print(table.to_string(index=False))
table.to_csv("results/final_comparison.csv", index=False)

# Confusion matrices.. caught, missed and false alarms.
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, (m, pred) in zip(axes, preds.items()):
    ConfusionMatrixDisplay(confusion_matrix(y, pred),
                           display_labels=["no failure", "failure"]
                           ).plot(ax=ax, colorbar=False, values_format="d")
    ax.set_title(m)
plt.tight_layout()
plt.savefig("figures/confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.show()

# Precision-recall curves plotting
# A model whose curve sits higher is better across all thresholds.
# Because the models are really choosing different trade-off points,
# this is a fairer comparison than a single cutoff.
for m, p in probs.items():
    prec, rec, _ = precision_recall_curve(y, p)
    plt.plot(rec, prec, label=f"{m} (AP = {average_precision_score(y, p):.2f})")
plt.xlabel("Recall"); plt.ylabel("Precision")
plt.title("Precision-recall curves (test set)")
plt.legend()
plt.savefig("figures/pr_curves.png", dpi=150, bbox_inches="tight")
plt.show()

# Error analysis: which failure types does each model catch?
# We can find here which failures are most often missed
types = ["TWF", "HDF", "PWF", "OSF", "RNF"]   # used for analysis only
is_fail = y == 1
caught = pd.DataFrame({m: p[is_fail] for m, p in preds.items()},
                      index=X_test.index[is_fail])
fail_raw = test_raw.loc[caught.index]

print("\nCaught failures by failure type (test set):")
out = []
for t in types:
    mask = fail_raw[t] == 1
    out.append({"Type": t, "Count": int(mask.sum()),
                **{m: int(caught.loc[mask, m].sum()) for m in preds}})
no_type = fail_raw[types].sum(axis=1) == 0
out.append({"Type": "none recorded", "Count": int(no_type.sum()),
            **{m: int(caught.loc[no_type, m].sum()) for m in preds}})
print(pd.DataFrame(out).to_string(index=False))

# Failures missed by all the models
cols = ["Type", "Air temperature [K]", "Process temperature [K]",
        "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"] + types
missed_all = caught.sum(axis=1) == 0
print(f"\nFailures missed by all three models: {missed_all.sum()}")
print(fail_raw.loc[missed_all, cols].to_string())

# False alarms of MLP-B vs true failures and true normals
pred_b = preds["MLP-B"]
groups = {"false alarms": (pred_b == 1) & (y == 0),
          "true failures caught": (pred_b == 1) & (y == 1),
          "normal, correctly ignored": (pred_b == 0) & (y == 0)}
num = ["Air temperature [K]", "Process temperature [K]",
       "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
print("\nMean sensor values (MLP-B):")
print(pd.DataFrame({g: test_raw[m][num].mean() for g, m in groups.items()}).round(1))