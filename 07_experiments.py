import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from data_prep import load_and_split, SEED

EPOCHS = 3000
PATIENCE = 300
LEARNING_RATES = [0.001, 0.003, 0.005]
SEEDS = [0, 1, 2, 3, 4]      # different random starting weights

X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()
# the test set is loaded by the helper but NEVER used in this script

def to_tensor(X, y):
    return (torch.tensor(X.values, dtype=torch.float32),
            torch.tensor(y.values, dtype=torch.float32).unsqueeze(1))

Xtr, ytr = to_tensor(X_train, y_train)
Xva, yva = to_tensor(X_val, y_val)

pos_weight = torch.tensor([(y_train == 0).sum() / (y_train == 1).sum()],
                          dtype=torch.float32)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

def build_model(name):
    if name == "MLP-A":
        return nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 1))
    return nn.Sequential(nn.Linear(8, 64), nn.ReLU(),
                         nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

def train_one(name, lr, seed):
    torch.manual_seed(seed)
    model = build_model(name)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_val, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(EPOCHS):
        model.train()
        optimizer.zero_grad()
        loss_fn(model(Xtr), ytr).backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xva), yva).item()
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch + 1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif (epoch + 1) - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = (torch.sigmoid(model(Xva)).squeeze().numpy() > 0.5).astype(int)
    return best_val, f1_score(y_val, pred, average="macro"), best_epoch

print(f"{'model':6s} {'LR':>6s} | {'val loss':>16s} | {'val macro-F1':>16s} | {'best epoch':>10s}")
for name in ["MLP-A", "MLP-B"]:
    for lr in LEARNING_RATES:
        results = np.array([train_one(name, lr, s) for s in SEEDS])
        m, sd = results.mean(axis=0), results.std(axis=0)
        print(f"{name:6s} {lr:6.3f} | {m[0]:.3f} +/- {sd[0]:.3f}  | "
              f"{m[1]:.3f} +/- {sd[1]:.3f}  | {m[2]:8.0f}")