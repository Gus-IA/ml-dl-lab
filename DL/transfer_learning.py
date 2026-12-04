import requests
import zipfile
import io

url = "https://mymldatasets.s3.eu-de.cloud-object-storage.appdomain.cloud/flowers.zip"

response = requests.get(url)
response.raise_for_status()

with zipfile.ZipFile(io.BytesIO(response.content)) as zip_file:
    zip_file.extractall("flowers")

print("Dataset descargado y descomprimido en la carpeta 'flowers'.")

import os

PATH = "flowers/flowers"

classes = os.listdir(PATH)
print(classes)

imgs, labels = [], []

for i, lab in enumerate(classes):
    paths = os.listdir(f"{PATH}/{lab}")
    print(f"Categoría: {lab}. Imágenes: {len(paths)}")
    paths = [p for p in paths if p[-3:] == "jpg"]
    imgs += [f"{PATH}/{lab}/{img}" for img in paths]
    labels += [i] * len(paths)


import random
from skimage import io
import matplotlib.pyplot as plt

fig, axs = plt.subplots(3, 5, figsize=(10, 6))

for _ax in axs:
    for ax in _ax:
        ix = random.randint(0, len(imgs) - 1)
        img = io.imread(imgs[ix])
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(classes[labels[ix]])

plt.show()


from sklearn.model_selection import train_test_split

train_imgs, test_imgs, train_labels, test_labels = train_test_split(
    imgs, labels, test_size=0.2, stratify=labels
)

len(train_imgs), len(test_imgs)

import torch

device = "cuda" if torch.cuda.is_available() else "cpu"


class Dataset(torch.utils.data.Dataset):
    def __init__(self, X, y, trans, device):
        self.X = X
        self.y = y
        self.trans = trans
        self.device = device

    def __len__(self):
        return len(self.X)

    def __getitem__(self, ix):
        # cargar la imagen
        img = io.imread(self.X[ix])
        # aplicar transformaciones
        if self.trans:
            img = self.trans(image=img)["image"]
        return torch.from_numpy(img / 255.0).float().permute(2, 0, 1), torch.tensor(
            self.y[ix]
        )


import albumentations as A

trans = A.Compose([A.Resize(224, 224)])

dataset = {
    "train": Dataset(train_imgs, train_labels, trans, device),
    "test": Dataset(test_imgs, test_labels, trans, device),
}

len(dataset["train"]), len(dataset["test"])

fig, axs = plt.subplots(3, 5, figsize=(10, 6))
for _ax in axs:
    for ax in _ax:
        ix = random.randint(0, len(dataset["train"]) - 1)
        img, lab = dataset["train"][ix]
        ax.imshow(img.permute(1, 2, 0))
        ax.axis("off")
        ax.set_title(classes[lab])
plt.show()

dataloader = {
    "train": torch.utils.data.DataLoader(
        dataset["train"], batch_size=64, shuffle=True, pin_memory=True
    ),
    "test": torch.utils.data.DataLoader(dataset["test"], batch_size=256, shuffle=False),
}

imgs, labels = next(iter(dataloader["train"]))
print(imgs.shape)

import torchvision

resnet = torchvision.models.resnet18()


class Model(torch.nn.Module):
    def __init__(self, n_outputs=5, pretrained=False, freeze=False):
        super().__init__()
        # descargamos resnet
        resnet = torchvision.models.resnet18(pretrained=pretrained)
        # nos quedamos con todas las capas menos la última
        self.resnet = torch.nn.Sequential(*list(resnet.children())[:-1])
        if freeze:
            for param in self.resnet.parameters():
                param.requires_grad = False
        # añadimos una nueva capa lineal para llevar a cabo la clasificación
        self.fc = torch.nn.Linear(512, n_outputs)
        self.freeze = freeze

    def forward(self, x):
        if self.freeze:
            with torch.no_grad():
                x = self.resnet(x)
        else:
            x = self.resnet(x)
        x = x.view(x.shape[0], -1)
        x = self.fc(x)
        return x

    def unfreeze(self):
        self.freeze = False
        for param in self.resnet.parameters():
            param.requires_grad = True


model = Model()
outputs = model(torch.randn(64, 3, 224, 224))
print(outputs.shape)

from tqdm import tqdm
import numpy as np


def fit(model, dataloader, epochs=5, lr=1e-2):
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss()
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, train_acc = [], []
        bar = tqdm(dataloader["train"])
        for batch in bar:
            X, y = batch
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            y_hat = model(X)
            loss = criterion(y_hat, y)
            loss.backward()
            optimizer.step()
            train_loss.append(loss.item())
            acc = (y == torch.argmax(y_hat, axis=1)).sum().item() / len(y)
            train_acc.append(acc)
            bar.set_description(
                f"loss {np.mean(train_loss):.5f} acc {np.mean(train_acc):.5f}"
            )
        bar = tqdm(dataloader["test"])
        val_loss, val_acc = [], []
        model.eval()
        with torch.no_grad():
            for batch in bar:
                X, y = batch
                X, y = X.to(device), y.to(device)
                y_hat = model(X)
                loss = criterion(y_hat, y)
                val_loss.append(loss.item())
                acc = (y == torch.argmax(y_hat, axis=1)).sum().item() / len(y)
                val_acc.append(acc)
                bar.set_description(
                    f"val_loss {np.mean(val_loss):.5f} val_acc {np.mean(val_acc):.5f}"
                )
        print(
            f"Epoch {epoch}/{epochs} loss {np.mean(train_loss):.5f} val_loss {np.mean(val_loss):.5f} acc {np.mean(train_acc):.5f} val_acc {np.mean(val_acc):.5f}"
        )


model = Model()
fit(model, dataloader, epochs=15)

model = Model(pretrained=True, freeze=True)

fit(model, dataloader)

model = Model(pretrained=True, freeze=False)

fit(model, dataloader)

model = Model(pretrained=True, freeze=True)
fit(model, dataloader)
model.unfreeze()
fit(model, dataloader, lr=1e-4)

optimizer = torch.optim.Adam(
    [
        {"params": model.resnet.parameters(), "lr": 1e-4},
        {"params": model.fc.parameters(), "lr": 1e-3},
    ]
)
