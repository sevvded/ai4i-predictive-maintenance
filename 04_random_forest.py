from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from data_prep import load_and_split, SEED

X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()

# Random Forest: many decision trees voting together

rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED)
# builds 200 decision trees on random parts of the data and lets them vote.
# class_weight="balanced" -> mistakes on the rare failure class cost more.

rf.fit(X_train, y_train)    # train on the training set only

# print results on validation and test
for name, X, y in [("VALIDATION", X_val, y_val), ("TEST", X_test, y_test)]:
    pred = rf.predict(X)
    print(f"\n--- {name} ---")
    print(confusion_matrix(y, pred))
    print(classification_report(y, pred, target_names=["no failure", "failure"]))
    print("macro-F1:", round(f1_score(y, pred, average="macro"), 3))

# test the boxplot prediction
print("\nFeature importances:")
for feat, imp in sorted(zip(X_train.columns, rf.feature_importances_), key=lambda t: -t[1]):
    print(f"{feat:28s} {imp:.3f}")