import torchvision
from torch import torch

trainset = torchvision.datasets.CIFAR10(root="./data", train=True, download=True)
testset = torchvision.datasets.CIFAR10(root="./data", train=False, download=True)

classes = (
    "plane",
    "car",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

len(trainset), len(testset)

import random
import matplotlib.pyplot as plt

r, c = 3, 5
plt.figure(figsize=(c * 3, r * 3))
for row in range(r):
    for col in range(c):
        index = c * row + col
        plt.subplot(r, c, index + 1)
        ix = random.randint(0, len(trainset) - 1)
        img, label = trainset[ix]
        plt.imshow(img)
        plt.axis("off")
        plt.title(classes[label])
plt.subplots_adjust(wspace=0.2, hspace=0.5)
plt.show()

import numpy as np

train_images = np.array([np.array(img) for img, label in trainset])
X_test = np.array([np.array(img) for img, label in testset])

train_labels = np.array([label for img, label in trainset])
y_test = np.array([label for img, label in testset])

X_train, X_val, X_subset = (
    train_images[:40000],
    train_images[40000:],
    train_images[:5000],
)
y_train, y_val, y_subset = (
    train_labels[:40000],
    train_labels[40000:],
    train_labels[:5000],
)

print(X_train.shape, X_val.shape, X_test.shape, X_subset.shape)


class Dataset(torch.utils.data.Dataset):
    def __init__(self, X, Y):
        self.X = torch.from_numpy(X / 255.0).float().cuda().view(-1, 32 * 32 * 3)
        self.Y = torch.from_numpy(Y).long().cuda()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, ix):
        return self.X[ix], self.Y[ix]


dataset = {
    "train": Dataset(X_subset, y_subset),
    "val": Dataset(X_val, y_val),
}

dataloader = {
    "train": torch.utils.data.DataLoader(dataset["train"], batch_size=32, shuffle=True),
    "val": torch.utils.data.DataLoader(dataset["val"], batch_size=1000, shuffle=False),
}

len(dataset["train"]), len(dataset["val"])

from sklearn.metrics import accuracy_score


def softmax(x):
    return torch.exp(x) / torch.exp(x).sum(axis=-1, keepdims=True)


def build_model(D_in=32 * 32 * 3, H=100, D_out=10):
    return torch.nn.Sequential(
        torch.nn.Linear(D_in, H),
        torch.nn.ReLU(),
        torch.nn.Linear(H, H),
        torch.nn.ReLU(),
        torch.nn.Linear(H, D_out),
    ).cuda()


def fit(model, dataloader, epochs=100, log_each=10, weight_decay=0):
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=weight_decay)
    l, acc = [], []
    val_l, val_acc = [], []
    for e in range(1, epochs + 1):
        _l, _acc = [], []
        model.train()
        for x_b, y_b in dataloader["train"]:
            y_pred = model(x_b)
            loss = criterion(y_pred, y_b)
            _l.append(loss.item())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            y_probas = torch.argmax(softmax(y_pred), axis=1)
            _acc.append(
                accuracy_score(y_b.cpu().numpy(), y_probas.cpu().detach().numpy())
            )
        l.append(np.mean(_l))
        acc.append(np.mean(_acc))
        model.eval()
        _l, _acc = [], []
        with torch.no_grad():
            for x_b, y_b in dataloader["val"]:
                y_pred = model(x_b)
                loss = criterion(y_pred, y_b)
                _l.append(loss.item())
                y_probas = torch.argmax(softmax(y_pred), axis=1)
                _acc.append(accuracy_score(y_b.cpu().numpy(), y_probas.cpu().numpy()))
        val_l.append(np.mean(_l))
        val_acc.append(np.mean(_acc))
        if not e % log_each:
            print(
                f"Epoch {e}/{epochs} loss {l[-1]:.5f} acc {acc[-1]:.5f} val_loss {val_l[-1]:.5f} val_acc {val_acc[-1]:.5f}"
            )
    return {
        "epoch": list(range(1, epochs + 1)),
        "loss": l,
        "acc": acc,
        "val_loss": val_l,
        "val_acc": val_acc,
    }


model = build_model()
hist = fit(model, dataloader)

import pandas as pd

fig = plt.figure(dpi=200, figsize=(10, 3))
ax = plt.subplot(121)
pd.DataFrame(hist).plot(x="epoch", y=["loss", "val_loss"], grid=True, ax=ax)
ax = plt.subplot(122)
pd.DataFrame(hist).plot(x="epoch", y=["acc", "val_acc"], grid=True, ax=ax)
plt.show()

model = build_model()
hist = fit(model, dataloader, weight_decay=0.01)

fig = plt.figure(dpi=200, figsize=(10, 3))
ax = plt.subplot(121)
pd.DataFrame(hist).plot(x="epoch", y=["loss", "val_loss"], grid=True, ax=ax)
ax = plt.subplot(122)
pd.DataFrame(hist).plot(x="epoch", y=["acc", "val_acc"], grid=True, ax=ax)
plt.show()


def fit(model, dataloader, epochs=100, log_each=10, weight_decay=0, early_stopping=0):
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=weight_decay)
    l, acc = [], []
    val_l, val_acc = [], []
    best_acc, step = 0, 0
    for e in range(1, epochs + 1):
        _l, _acc = [], []
        model.train()
        for x_b, y_b in dataloader["train"]:
            y_pred = model(x_b)
            loss = criterion(y_pred, y_b)
            _l.append(loss.item())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            y_probas = torch.argmax(softmax(y_pred), axis=1)
            _acc.append(
                accuracy_score(y_b.cpu().numpy(), y_probas.cpu().detach().numpy())
            )
        l.append(np.mean(_l))
        acc.append(np.mean(_acc))
        model.eval()
        _l, _acc = [], []
        with torch.no_grad():
            for x_b, y_b in dataloader["val"]:
                y_pred = model(x_b)
                loss = criterion(y_pred, y_b)
                _l.append(loss.item())
                y_probas = torch.argmax(softmax(y_pred), axis=1)
                _acc.append(accuracy_score(y_b.cpu().numpy(), y_probas.cpu().numpy()))
        val_l.append(np.mean(_l))
        val_acc.append(np.mean(_acc))
        # guardar mejor modelo
        if val_acc[-1] > best_acc:
            best_acc = val_acc[-1]
            torch.save(model.state_dict(), "ckpt.pt")
            step = 0
            print(f"Mejor modelo guardado con acc {best_acc:.5f} en epoch {e}")
        step += 1
        # parar
        if early_stopping and step > early_stopping:
            print(
                f"Entrenamiento detenido en epoch {e} por no mejorar en {early_stopping} epochs seguidas"
            )
            break
        if not e % log_each:
            print(
                f"Epoch {e}/{epochs} loss {l[-1]:.5f} acc {acc[-1]:.5f} val_loss {val_l[-1]:.5f} val_acc {val_acc[-1]:.5f}"
            )
    # cargar mejor modelo
    model.load_state_dict(torch.load("ckpt.pt"))
    return {
        "epoch": list(range(1, len(l) + 1)),
        "loss": l,
        "acc": acc,
        "val_loss": val_l,
        "val_acc": val_acc,
    }


model = build_model()
hist = fit(model, dataloader, early_stopping=10)

fig = plt.figure(dpi=200, figsize=(10, 3))
ax = plt.subplot(121)
pd.DataFrame(hist).plot(x="epoch", y=["loss", "val_loss"], grid=True, ax=ax)
ax = plt.subplot(122)
pd.DataFrame(hist).plot(x="epoch", y=["acc", "val_acc"], grid=True, ax=ax)
plt.show()


def build_model(D_in=32 * 32 * 3, H=100, D_out=10, p=0):
    return torch.nn.Sequential(
        torch.nn.Linear(D_in, H),
        torch.nn.ReLU(),
        torch.nn.Dropout(p),
        torch.nn.Linear(H, H),
        torch.nn.ReLU(),
        torch.nn.Dropout(p),
        torch.nn.Linear(H, D_out),
    ).cuda()


model = build_model(p=0.5)
hist = fit(model, dataloader)

fig = plt.figure(dpi=200, figsize=(10, 3))
ax = plt.subplot(121)
pd.DataFrame(hist).plot(x="epoch", y=["loss", "val_loss"], grid=True, ax=ax)
ax = plt.subplot(122)
pd.DataFrame(hist).plot(x="epoch", y=["acc", "val_acc"], grid=True, ax=ax)
plt.show()

# ahora sí que usamos todos los datos

dataset = {
    "train": Dataset(X_train, y_train),
    "val": Dataset(X_val, y_val),
}

dataloader = {
    "train": torch.utils.data.DataLoader(dataset["train"], batch_size=32, shuffle=True),
    "val": torch.utils.data.DataLoader(dataset["val"], batch_size=1000, shuffle=False),
}

len(dataset["train"]), len(dataset["val"])

model = build_model()
hist = fit(model, dataloader, early_stopping=10)

fig = plt.figure(dpi=200, figsize=(10, 3))
ax = plt.subplot(121)
pd.DataFrame(hist).plot(x="epoch", y=["loss", "val_loss"], grid=True, ax=ax)
ax = plt.subplot(122)
pd.DataFrame(hist).plot(x="epoch", y=["acc", "val_acc"], grid=True, ax=ax)
plt.show()

from albumentations import (
    Compose,
    RandomCrop,
    Resize,
    HorizontalFlip,
    ToGray,
    RGBShift,
    OneOf,
)

trans = Compose(
    [
        RandomCrop(24, 24),
        Resize(32, 32),
        HorizontalFlip(),
        OneOf([ToGray(p=0.2), RGBShift(p=0.3)]),
    ]
)

idx = 0
r, c = 3, 6
plt.figure(figsize=(c * 3, r * 3))
for row in range(r):
    for col in range(c):
        ix = c * row + col
        plt.subplot(r, c, ix + 1)
        img, label = trainset[idx]
        # apply transformation
        img = trans(image=np.array(img))["image"]
        plt.imshow(img)
        plt.axis("off")
plt.subplots_adjust(wspace=0.1, hspace=0.2)
plt.show()


class Dataset(torch.utils.data.Dataset):
    def __init__(self, X, Y, trans=None):
        self.X = X
        self.Y = Y
        self.trans = trans

    def __len__(self):
        return len(self.X)

    def __getitem__(self, ix):
        img = self.X[ix]
        if self.trans:
            img = trans(image=img)["image"]
        img = torch.from_numpy(img / 255.0).float().cuda().view(-1)
        label = torch.tensor(self.Y[ix]).long().cuda()
        return img, label


dataset = {
    "train": Dataset(X_train, y_train, trans=trans),
    "val": Dataset(X_val, y_val),
}

dataloader = {
    "train": torch.utils.data.DataLoader(dataset["train"], batch_size=32, shuffle=True),
    "val": torch.utils.data.DataLoader(dataset["val"], batch_size=1000, shuffle=False),
}

len(dataset["train"]), len(dataset["val"])

model = build_model()
hist = fit(model, dataloader)

fig = plt.figure(dpi=200, figsize=(10, 3))
ax = plt.subplot(121)
pd.DataFrame(hist).plot(x="epoch", y=["loss", "val_loss"], grid=True, ax=ax)
ax = plt.subplot(122)
pd.DataFrame(hist).plot(x="epoch", y=["acc", "val_acc"], grid=True, ax=ax)
plt.show()
