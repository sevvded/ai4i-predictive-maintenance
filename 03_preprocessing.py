from data_prep import load_and_split, NUMERIC_COLS

X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()

print("Shapes (rows, columns):")
print("train:", X_train.shape, " val:", X_val.shape, " test:", X_test.shape)

print("\nFailures in each split:")
for name, y in [("train", y_train), ("val", y_val), ("test", y_test)]:
    print(f"{name}: {y.sum()} failures out of {len(y)} ({y.mean()*100:.2f}%)")

print("\nInput columns:")
print(list(X_train.columns))

print("\nTrain mean/std after scaling (should be ~0 and ~1):")
print(X_train[NUMERIC_COLS].agg(["mean", "std"]).round(3))

print("\nFirst rows of the training inputs:")
print(X_train.head())