import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from data_prep import load_and_split, SEED

# these settings will be the same as mlp-a
LR = 0.003
EPOCHS = 3000
PATIENCE = 300

torch.manual_seed(SEED)
np.random.seed(SEED)
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

# pandas data -> pyTorch tensors
X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()

def to_tensor(X, y):
    return (torch.tensor(X.values, dtype=torch.float32),
            torch.tensor(y.values, dtype=torch.float32).unsqueeze(1))

Xtr, ytr = to_tensor(X_train, y_train)
Xva, yva = to_tensor(X_val, y_val)
Xte, yte = to_tensor(X_test, y_test)

# 8 inputs -> 64 hidden neurons (ReLU) -> 32 hidden neurons (ReLU) -> 1 output
# since the only difference to mlp-a is a second (wider) hidden layer;
# the difference in mlp-a and mlp-b results will come from:
# the architecture diff. not the settings diff.
model = nn.Sequential(
    nn.Linear(8, 64),
    nn.ReLU(),
    nn.Linear(64, 32),   # 2nd hidden layer which is the only diff
    nn.ReLU(),
    nn.Linear(32, 1),
)

# loss with class weights (same as mlp-a)
pos_weight = torch.tensor([(y_train == 0).sum() / (y_train == 1).sum()], dtype=torch.float32)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# loop for training
train_losses, val_losses = [], []
best_val, best_state, best_epoch = float("inf"), None, 0

for epoch in range(EPOCHS):
    model.train()
    optimizer.zero_grad()
    loss = loss_fn(model(Xtr), ytr)
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():   # dont track gradients here, we are just measuring
        val_loss = loss_fn(model(Xva), yva)
    train_losses.append(loss.item())
    val_losses.append(val_loss.item())

    if val_loss.item() < best_val:
        best_val = val_loss.item()
        best_epoch = epoch + 1
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    elif (epoch + 1) - best_epoch >= PATIENCE:
        print(f"Early stopping at epoch {epoch + 1}")
        break

    if (epoch + 1) % 100 == 0:
        print(f"epoch {epoch+1:4d}  train loss {loss.item():.4f}  val loss {val_loss.item():.4f}")

model.load_state_dict(best_state)   # this one tells the machine to use best epoch
# so we dont change epoch manually
print(f"\nBest epoch (lowest validation loss): {best_epoch}")

# curve plotting
plt.plot(train_losses, label="train")
plt.plot(val_losses, label="validation")
plt.axvline(best_epoch, color="gray", linestyle="--", label=f"best epoch ({best_epoch})")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("MLP-B learning curves")
plt.legend()
plt.savefig("figures/mlp_b_curves.png", dpi=150, bbox_inches="tight")
plt.show()

# evaluate
def evaluate(name, X, y_true):
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(X)).squeeze().numpy()
    pred = (prob > 0.5).astype(int)
    print(f"\n***** {name} *****")
    print(confusion_matrix(y_true, pred))
    print(classification_report(y_true, pred, target_names=["no failure", "failure"]))
    print("macro-F1:", round(f1_score(y_true, pred, average="macro"), 3))
    return prob

evaluate("VALIDATION", Xva, y_val)
test_prob = evaluate("TEST", Xte, y_test)
np.save("results/mlp_b_test_prob.npy", test_prob)   # results are saved