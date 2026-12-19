import numpy as np
import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from data_prep import load_and_split, SEED

# settings
LR = 0.003
EPOCHS = 3000
PATIENCE = 300 # stop if val hasnt improved after 300 epochs

# Fix the random seeds so the results are reproducible
torch.manual_seed(SEED)
np.random.seed(SEED)

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

# pandas data -> PyTorch tensors
X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()

def to_tensor(X, y):
    return (torch.tensor(X.values, dtype=torch.float32),
            torch.tensor(y.values, dtype=torch.float32).unsqueeze(1))

Xtr, ytr = to_tensor(X_train, y_train)
Xva, yva = to_tensor(X_val, y_val)
Xte, yte = to_tensor(X_test, y_test)

#  8 inputs -> 32 hidden (ReLU) -> 1 output
model = nn.Sequential(  # this stacks the layers in order
    nn.Linear(8, 32),   # hidden layer: 8 inputs, 32 neurons. forms z=wx+b
    nn.ReLU(),          # activation
    nn.Linear(32, 1),   # output layer: outputs one raw number
)

# Loss with class weighting
# pos_weight = (#normal rows) / (#failure rows) makes a missed failure
# cost about 28x more than a false alarm
pos_weight = torch.tensor([(y_train == 0).sum() / (y_train == 1).sum()], dtype=torch.float32)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight) # BCE with sigmoid inside
optimizer = torch.optim.Adam(model.parameters(), lr=LR) # decides how tto change w and b for the best nu(lr)
# model has no sigmoid on output layer bcs:
# we apply torch.sigmoid only when we need


# loop for the training part
train_losses, val_losses = [], []
best_val, best_state, best_epoch = float("inf"), None, 0

for epoch in range(EPOCHS):
    model.train()
    optimizer.zero_grad()
    loss = loss_fn(model(Xtr), ytr)
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        val_loss = loss_fn(model(Xva), yva)
    train_losses.append(loss.item())
    val_losses.append(val_loss.item())

    # remember the weights from the epoch with the lowest validation loss
    if val_loss.item() < best_val:
        best_val = val_loss.item()
        best_epoch = epoch + 1
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    elif (epoch + 1) - best_epoch >= PATIENCE:
        print(f"Early stopping at epoch {epoch + 1}")
        break
    if (epoch + 1) % 100 == 0:
        print(f"epoch {epoch+1:4d}  train loss {loss.item():.4f}  val loss {val_loss.item():.4f}")

model.load_state_dict(best_state)   # restore the best weights before evaluating
print(f"\nBest epoch (lowest validation loss): {best_epoch}")

# learning curves plotting
plt.plot(train_losses, label="train")
plt.plot(val_losses, label="validation")
plt.axvline(best_epoch, color="gray", linestyle="--", label=f"best epoch ({best_epoch})")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("MLP-A learning curves")
plt.legend()
plt.savefig("figures/mlp_a_curves.png", dpi=150, bbox_inches="tight")
plt.show()

# evaluation
def evaluate(name, X, y_true):
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(X)).squeeze().numpy()  # logit -> probability
    pred = (prob > 0.5).astype(int)                       # threshold at 0.5
    print(f"\n^^^^^^ {name} ^^^^^^")
    print(confusion_matrix(y_true, pred))
    print(classification_report(y_true, pred, target_names=["no failure", "failure"]))
    print("macro-F1:", round(f1_score(y_true, pred, average="macro"), 3))
    return prob
evaluate("VALIDATION", Xva, y_val)
test_prob = evaluate("TEST", Xte, y_test)
np.save("results/mlp_a_test_prob.npy", test_prob)