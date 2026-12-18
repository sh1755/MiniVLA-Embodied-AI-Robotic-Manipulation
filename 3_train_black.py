import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import MiniVLA, Tokenizer

torch.manual_seed(42)
np.random.seed(42)

ROOT = Path("real")
cfg = json.loads((ROOT / "config.json").read_text())

epochs = 30
batch_size = 64

I, S, A, L, E = [], [], [], [], []
files = []

# Load black-cube demonstrations only
for p in sorted((ROOT / "data").glob("demo_*.npz")):
    with np.load(p) as d:

        if str(d["colour"]) != "black":
            continue

        assert str(d["domain"]) == "real"
        assert json.loads(str(d["capture_config"])) == cfg

        images = d["images"]
        states = d["states"]
        actions = d["actions"]

        assert len(images) == len(states) == len(actions)
        assert images.shape[1:] == (64, 64, 3)
        assert np.isfinite(states).all()
        assert np.isfinite(actions).all()
        assert np.abs(actions[:, :3]).max() <= cfg["max_step_m"] + 1e-6
        assert np.isin(actions[:, 3], [0, 1]).all()

        ep = len(files)
        files.append(p)

        I.append(images)
        S.append(states)
        A.append(actions)
        L.extend([str(d["instruction"])] * len(images))
        E.extend([ep] * len(images))

        print("Loaded:", p.name, len(images), "samples")

assert len(files) >= 2

I = np.concatenate(I)
S = np.concatenate(S)
A = np.concatenate(A)
E = np.array(E)

tok = Tokenizer(
    [t.format(c=c)
     for t in cfg["templates"]
     for c in cfg["colours"]] + L
)

X = torch.from_numpy(I).permute(0, 3, 1, 2).contiguous()
T = torch.tensor([tok(t) for t in L])
St = torch.from_numpy(S).float()
D = torch.from_numpy(A[:, :3] / cfg["max_step_m"]).float()
G = torch.from_numpy(A[:, 3]).float()

# Independent demonstration-level validation
val_ep = len(files) - 1
tr = np.where(E != val_ep)[0]
va = np.where(E == val_ep)[0]

print("\nTraining samples:", len(tr))
print("Validation samples:", len(va))
print("Validation demo:", files[val_ep].name)

model = MiniVLA(len(tok.vocab), cfg["image_size"], True)

opt = torch.optim.AdamW(
    model.parameters(), lr=0.001, weight_decay=0.0001
)

sched = torch.optim.lr_scheduler.CosineAnnealingLR(
    opt, epochs
)

def run(idx, augment=False):

    x = X[idx].float() / 255.0

    if augment:
        x = (x * np.random.uniform(0.9, 1.1)).clamp(0, 1)

    pd, pg = model(x, T[idx], St[idx])

    motion_loss = F.mse_loss(pd, D[idx])
    grip_loss = F.binary_cross_entropy_with_logits(
        pg, G[idx]
    )

    loss = motion_loss + 0.5 * grip_loss

    accuracy = (
        (pg > 0) == (G[idx] > 0.5)
    ).float().mean()

    return loss, accuracy

history = []
best = float("inf")
start = time.time()

for e in range(epochs):

    model.train()
    np.random.shuffle(tr)

    total_loss = 0

    for i in range(0, len(tr), batch_size):
        idx = tr[i:i + batch_size]

        loss, _ = run(idx, augment=True)

        opt.zero_grad()
        loss.backward()
        opt.step()

        total_loss += loss.item() * len(idx)

    sched.step()

    model.eval()

    with torch.no_grad():
        vl, acc = run(va)

    train_loss = total_loss / len(tr)

    history.append({
        "epoch": e + 1,
        "train": train_loss,
        "val": float(vl),
        "grip_acc": float(acc)
    })

    print(
        f"Epoch {e+1:02d}/{epochs} | "
        f"Train: {train_loss:.6f} | "
        f"Val: {float(vl):.6f} | "
        f"Gripper accuracy: {float(acc)*100:.1f}% | "
        f"{time.time()-start:.0f}s",
        flush=True
    )

    if float(vl) < best:
        best = float(vl)

        torch.save({
            "model": model.state_dict(),
            "vocab": tok.vocab,
            "image_size": cfg["image_size"],
            "use_language": True,
            "max_step_m": cfg["max_step_m"],
            "n_demos": len(files),
            "domain": "real",
            "colours": ["black"],
            "capture_config": cfg,
            "validation_demo": files[val_ep].name
        }, ROOT / "policy_black.pt")

    (ROOT / "policy_black_history.json").write_text(
        json.dumps(history, indent=2)
    )

print("\nTRAINING COMPLETE")
print("Best validation loss:", best)
print("Model saved: real/policy_black.pt")
