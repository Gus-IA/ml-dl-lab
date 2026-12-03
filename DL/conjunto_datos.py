from sklearn.datasets import fetch_openml
import numpy as np

mnist = fetch_openml("mnist_784", version=1)
X, Y = mnist["data"].values.astype(np.float32), mnist["target"].values.astype(int)

import torch


class Dataset(torch.utils.data.Dataset):

    # constructor
    def __init__(self, X, Y):
        self.X = torch.tensor(X).float()
        self.Y = torch.tensor(Y).long()

    # cantidad de muestras en el dataset
    def __len__(self):
        return len(self.X)

    # devolvemos el elemento `ix` del dataset
    def __getitem__(self, ix):
        return self.X[ix], self.Y[ix]


from sklearn.metrics import accuracy_score


def softmax(x):
    return torch.exp(x) / torch.exp(x).sum(axis=-1, keepdims=True)


def train(model, epochs=30, batch_size=1000, log_each=10):
    dataset = Dataset(X, Y)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True
    )
    model.cuda()
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters())
    l, acc = [], []
    for e in range(1, epochs + 1):
        _l, _acc = [], []
        # entrenamiento
        model.train()
        for batch_ix, (x, y) in enumerate(dataloader):
            x, y = x.cuda(), y.cuda()
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                y_pred = model(x)
                loss = criterion(y_pred, y)
            _l.append(loss.item())
            y_probas = torch.argmax(softmax(y_pred), axis=1)
            _acc.append(
                accuracy_score(y.cpu().numpy(), y_probas.cpu().detach().numpy())
            )
            loss.backward()
            optimizer.step()
        l.append(np.mean(_l))
        acc.append(np.mean(_acc))
        loss, current = loss.item(), (batch_ix + 1) * len(x)
        if e % log_each == 0:
            print(f"epoch: {e}/{epochs} loss: {loss:.4f} acc {acc[-1]:.5f}")
    return {"epoch": list(range(1, epochs + 1)), "loss": l, "acc": acc}


from torch.nn import Sequential as S
from torch.nn import Linear as L
from torch.nn import ReLU as R


def build_model(H=128):
    return S(L(784, H), R(), L(H, 10))


model = build_model()

hist = train(model, log_each=1)

import matplotlib.pyplot as plt
import pandas as pd

fig = plt.figure(dpi=200, figsize=(10, 3))
ax = plt.subplot(121)
pd.DataFrame(hist).plot(x="epoch", y="loss", grid=True, ax=ax)
ax = plt.subplot(122)
pd.DataFrame(hist).plot(x="epoch", y="acc", grid=True, ax=ax)
plt.show()


def train(
    model,
    epochs=30,
    batch_size=1000,
    dataloader=None,
    log_each=10,
    optimizer=None,
    scheduler=None,
):
    if dataloader is None:
        dataset = {
            "train": Dataset(
                X[:60000], Y[:60000]
            ),  # 60.000 imágenes para entrenamiento
            "val": Dataset(X[60000:], Y[60000:]),  # 10.000 imágenes para validación
        }
        dataloader = {
            "train": torch.utils.data.DataLoader(
                dataset["train"],
                batch_size=batch_size,
                shuffle=True,
                num_workers=4,
                pin_memory=True,
            ),
            "val": torch.utils.data.DataLoader(
                dataset["val"], batch_size=batch_size, num_workers=4, pin_memory=True
            ),
        }
    model.cuda()
    criterion = torch.nn.CrossEntropyLoss()
    if optimizer is None:
        optimizer = torch.optim.Adam(model.parameters())
    l, acc, lr = [], [], []
    val_l, val_acc = [], []
    for e in range(1, epochs + 1):
        _l, _acc = [], []
        for param_group in optimizer.param_groups:
            lr.append(param_group["lr"])
        # entrenamiento
        model.train()
        for batch_ix, (x, y) in enumerate(dataloader["train"]):
            x, y = x.cuda(), y.cuda()
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                y_pred = model(x)
                loss = criterion(y_pred, y)
            _l.append(loss.item())
            y_probas = torch.argmax(softmax(y_pred), axis=1)
            _acc.append(
                accuracy_score(y.cpu().numpy(), y_probas.cpu().detach().numpy())
            )
            loss.backward()
            optimizer.step()
        l.append(np.mean(_l))
        acc.append(np.mean(_acc))
        loss, current = loss.item(), (batch_ix + 1) * len(x)
        # validación
        model.eval()
        _l, _acc = [], []
        with torch.no_grad():
            for batch_ix, (x, y) in enumerate(dataloader["val"]):
                x, y = x.cuda(), y.cuda()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    y_pred = model(x)
                    loss = criterion(y_pred, y)
                    _l.append(loss.item())
                    y_probas = torch.argmax(softmax(y_pred), axis=1)
                    _acc.append(accuracy_score(y.cpu().numpy(), y_probas.cpu().numpy()))
        val_l.append(np.mean(_l))
        val_acc.append(np.mean(_acc))
        if scheduler:
            scheduler.step()
        if e % log_each == 0:
            print(
                f"Epoch {e}/{epochs} loss {l[-1]:.5f} acc {acc[-1]:.5f} val_loss {val_l[-1]:.5f} val_acc {val_acc[-1]:.5f}"
            )
    return {
        "epoch": list(range(1, epochs + 1)),
        "loss": l,
        "acc": acc,
        "val_loss": val_l,
        "val_acc": val_acc,
        "lr": lr,
    }


model = build_model()
hist = train(model, log_each=1)


def plot_hist(hist):
    fig = plt.figure(dpi=200, figsize=(10, 3))
    ax = plt.subplot(121)
    pd.DataFrame(hist).plot(x="epoch", y=["loss", "val_loss"], grid=True, ax=ax)
    ax = plt.subplot(122)
    pd.DataFrame(hist).plot(x="epoch", y=["acc", "val_acc"], grid=True, ax=ax)
    plt.show()


plot_hist(hist)

from sklearn.model_selection import KFold

FOLDS = 5
kf = KFold(n_splits=FOLDS)

# separamos en train y test
X_train, X_test, y_train, y_test = (
    X[:60000] / 255.0,
    X[60000:] / 255.0,
    Y[:60000],
    Y[60000:],
)

X_train.shape, X_test.shape, kf.get_n_splits(X)

train_accs, val_accs = [], []
models = []
# hacemos validación cruzada con datos de train
for k, (train_index, val_index) in enumerate(kf.split(X_train)):
    print("Fold:", k + 1)
    X_train_fold, X_val_fold = X_train[train_index], X_train[val_index]
    y_train_fold, y_val_fold = y_train[train_index], y_train[val_index]
    dataset = {
        "train": Dataset(X_train_fold, y_train_fold),
        "val": Dataset(X_val_fold, y_val_fold),
    }
    dataloader = {
        "train": torch.utils.data.DataLoader(
            dataset["train"], batch_size=100, shuffle=True
        ),
        "val": torch.utils.data.DataLoader(
            dataset["val"], batch_size=1000, shuffle=False
        ),
    }
    model = build_model()
    models.append(model)
    hist = train(model, dataloader=dataloader)
    train_accs.append(hist["acc"][-1])
    val_accs.append(hist["val_acc"][-1])

np.mean(train_accs), np.std(train_accs)
np.mean(val_accs), np.std(val_accs)

dataset = {"test": Dataset(X_test, y_test)}
dataloader = {"test": torch.utils.data.DataLoader(dataset["test"], batch_size=100)}
test_accs = []
with torch.no_grad():
    for model in models:
        model.eval()
        preds = torch.tensor([]).cuda()
        for batch_ix, (x, y) in enumerate(dataloader["test"]):
            x, y = x.cuda(), y.cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                y_pred = model(x)
                preds = torch.cat([preds, y_pred])
        preds = torch.mean(preds, axis=0)
        y_probas = torch.argmax(softmax(y_pred), axis=1)
        test_accs.append(accuracy_score(y.cpu().numpy(), y_probas.cpu().numpy()))

np.mean(test_accs), np.std(test_accs)

model = build_model()
optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
hist_sgd = train(model, optimizer=optimizer)

model = build_model()
optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
hist_momentum = train(model, optimizer=optimizer)

model = build_model()
optimizer = torch.optim.RMSprop(model.parameters(), lr=0.001)
hist_rms = train(model, optimizer=optimizer)

model = build_model()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
hist_adam = train(model, optimizer=optimizer)

fig = plt.figure(dpi=200, figsize=(4, 3))
ax = plt.subplot(111)
ax.plot(hist_sgd["val_acc"], label="sgd")
ax.plot(hist_momentum["val_acc"], label="momentum")
ax.plot(hist_rms["val_acc"], label="rms_prop")
ax.plot(hist_adam["val_acc"], label="adam")
ax.legend()
ax.grid(True)
ax.set_ylabel("val_acc")
ax.set_xlabel("epoch")
plt.show()
