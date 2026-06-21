"""绘制三组标注量的训练曲线：测试准确率和 mask ratio"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

results_dir = Path(__file__).resolve().parent / "results"
assets_dir = Path(__file__).resolve().parent / "assets"
assets_dir.mkdir(exist_ok=True)

labels = [40, 250, 4000]
dfs = {n: pd.read_csv(results_dir / f"log_labels{n}.csv") for n in labels}
usb_df = pd.read_csv(results_dir / "usb" / "log_labels250.csv")

fig, ax = plt.subplots(figsize=(7, 4))
for n in labels:
    df = dfs[n]
    ax.plot(df["step"], df["test_acc"] * 100, label=f"{n} labels")
ax.plot(usb_df["step"], usb_df["test_acc"] * 100, label="250 labels (USB)", linestyle="--")
ax.set_xlabel("Training Step")
ax.set_ylabel("Test Accuracy (%)")
ax.legend()
fig.tight_layout()
fig.savefig(assets_dir / "train_acc.png", dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
for n in labels:
    df = dfs[n]
    ax.plot(df["step"], df["mask_ratio"] * 100, label=f"{n} labels")
ax.plot(usb_df["step"], usb_df["mask_ratio"] * 100, label="250 labels (USB)", linestyle="--")
ax.set_xlabel("Training Step")
ax.set_ylabel("Mask Ratio (%)")
ax.legend()
fig.tight_layout()
fig.savefig(assets_dir / "mask_ratio.png", dpi=200)
plt.close(fig)

print("Done. Saved to assets/train_acc.png and assets/mask_ratio.png")
