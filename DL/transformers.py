from sklearn.datasets import fetch_openml
import numpy as np
from torch import torch

mnist = fetch_openml("mnist_784", version=1)
X, Y = mnist["data"].values.astype(np.float32), mnist["target"].values.astype(int)


class Dataset(torch.utils.data.Dataset):
    def __init__(self, X, y, patch_size=(7, 7)):
        self.X = X
        self.y = y
        self.patch_size = patch_size

    def __len__(self):
        return len(self.X)

    def __getitem__(self, ix):
        image = torch.from_numpy(self.X[ix]).float().view(28, 28)  # 28 x 28
        h, w = self.patch_size
        patches = image.unfold(0, h, h).unfold(1, w, w)  # 4 x 4 x 7 x 7
        patches = patches.contiguous().view(-1, h * w)  # 16 x 49
        return patches, torch.tensor(self.y[ix]).long()


def train(model, epochs=5, batch_size=1000):
    dataset = {
        "train": Dataset(X[:60000], Y[:60000]),  # 60.000 imágenes para entrenamiento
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
    optimizer = torch.optim.Adam(model.parameters())
    for e in range(1, epochs + 1):
        print(f"epoch: {e}/{epochs}")
        # entrenamiento
        model.train()
        for batch_ix, (x, y) in enumerate(dataloader["train"]):
            x, y = x.cuda(), y.cuda()
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model(x)
                loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            if batch_ix % 10 == 0:
                loss, current = loss.item(), (batch_ix + 1) * len(x)
                print(f"loss: {loss:.4f} [{current:>5d}/{len(dataset['train']):>5d}]")
        # validación
        model.eval()
        val_loss, val_acc = [], []
        with torch.no_grad():
            for batch_ix, (x, y) in enumerate(dataloader["val"]):
                x, y = x.cuda(), y.cuda()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    outputs = model(x)
                    loss = criterion(outputs, y)
                val_loss.append(loss.item())
                val_acc.append((outputs.argmax(1) == y).float().mean().item())
        print(f"val_loss: {np.mean(val_loss):.4f} val_acc: {np.mean(val_acc):.4f}")


attn_dm = Dataset(X, Y)
imgs, labels = attn_dm[0]
print(imgs.shape, labels.shape)

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

fig = plt.figure(figsize=(5, 5))
for i in range(4):
    for j in range(4):
        ax = plt.subplot(4, 4, i * 4 + j + 1)
        ax.imshow(imgs[i * 4 + j].view(7, 7), cmap="gray")
        ax.axis("off")
plt.show()

# basado en: https://github.com/karpathy/minGPT/blob/master/mingpt/model.py

import math


class ScaledDotSelfAttention(torch.nn.Module):

    def __init__(self, n_embd):
        super().__init__()

        # key, query, value projections
        self.key = torch.nn.Linear(n_embd, n_embd)
        self.query = torch.nn.Linear(n_embd, n_embd)
        self.value = torch.nn.Linear(n_embd, n_embd)

    def forward(self, x):
        B, L, F = x.size()

        # calculate query, key, values
        k = self.key(x)  # (B, L, F)
        q = self.query(x)  # (B, L, F)
        v = self.value(x)  # (B, L, F)

        # attention (B, L, F) x (B, F, L) -> (B, L, L)
        att = (q @ k.transpose(1, 2)) * (1.0 / math.sqrt(k.size(-1)))
        att = torch.nn.functional.softmax(att, dim=-1)
        y = att @ v  # (B, L, L) x (B, L, F) -> (B, L, F)

        return y


class Model(torch.nn.Module):

    def __init__(self, n_embd=7 * 7, seq_len=4 * 4):
        super().__init__()
        self.attn = ScaledDotSelfAttention(n_embd)
        self.actn = torch.nn.ReLU(inplace=True)
        self.fc = torch.nn.Linear(n_embd * seq_len, 10)

    def forward(self, x):
        x = self.attn(x)
        y = self.fc(self.actn(x.view(x.size(0), -1)))
        return y


model = Model()

train(model)

# basado en: https://github.com/karpathy/minGPT/blob/master/mingpt/model.py

import math


class MultiHeadAttention(torch.nn.Module):

    def __init__(self, n_embd, n_heads):
        super().__init__()
        self.n_heads = n_heads

        # key, query, value projections
        self.key = torch.nn.Linear(n_embd, n_embd * n_heads)
        self.query = torch.nn.Linear(n_embd, n_embd * n_heads)
        self.value = torch.nn.Linear(n_embd, n_embd * n_heads)

        # output projection
        self.proj = torch.nn.Linear(n_embd * n_heads, n_embd)

    def forward(self, x):
        B, L, F = x.size()

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        k = self.key(x).view(B, L, F, self.n_heads).transpose(1, 3)  # (B, nh, L, F)
        q = self.query(x).view(B, L, F, self.n_heads).transpose(1, 3)  # (B, nh, L, F)
        v = self.value(x).view(B, L, F, self.n_heads).transpose(1, 3)  # (B, nh, L, F)

        # attention (B, nh, L, F) x (B, nh, F, L) -> (B, nh, L, L)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = torch.nn.functional.softmax(att, dim=-1)
        y = att @ v  # (B, nh, L, L) x (B, nh, L, F) -> (B, nh, L, F)
        y = (
            y.transpose(1, 2).contiguous().view(B, L, F * self.n_heads)
        )  # re-assemble all head outputs side by side

        return self.proj(y)


class Model(torch.nn.Module):

    def __init__(self, n_embd=7 * 7, seq_len=4 * 4, n_heads=4 * 4):
        super().__init__()
        self.attn = MultiHeadAttention(n_embd, n_heads)
        self.actn = torch.nn.ReLU(inplace=True)
        self.fc = torch.nn.Linear(n_embd * seq_len, 10)

    def forward(self, x):
        x = self.attn(x)
        y = self.fc(self.actn(x.view(x.size(0), -1)))
        return y


model = Model()

train(model)
