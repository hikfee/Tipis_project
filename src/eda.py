"""Проверка качества данных и графики."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import *

train, test = load("train_FD001.txt"), load("test_FD001.txt")
plots = ROOT / "results" / "plots"
for name, df in [("train", train), ("test", test)]:
    print(f"{name}: {df.shape}, двигателей {df.unit.nunique()}, пропусков {int(df.isna().sum().sum())}, "
          f"дубликатов {int(df.duplicated(['unit','cycle']).sum())}")
const = [c for c in SETTINGS + SENSORS if c not in USED]
print(train[const].agg(["nunique", "std"]).T.round(5))
life = train.groupby("unit").cycle.max()
print("Ресурс, циклов: мин", life.min(), "медиана", life.median(), "макс", life.max())

plt.figure(figsize=(7, 4))
plt.hist(life, bins=20, color="#167d7f", edgecolor="white")
plt.xlabel("Ресурс двигателя до отказа, циклы"); plt.ylabel("Число двигателей")
plt.title("Распределение ресурса (train)"); plt.tight_layout(); plt.savefig(plots / "life.png", dpi=160); plt.close()

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, s in zip(axes, ["s4", "s11", "s12"]):
    for unit, part in train[train.unit <= 20].groupby("unit"):
        ax.plot(part.cycle.max() - part.cycle, part[s].rolling(10).mean(), lw=0.8)
    ax.invert_xaxis(); ax.set_xlabel("Остаточный ресурс, циклы")
    ax.set_ylabel(f"{SENSOR_INFO[s][0].split(',')[0]}, {SENSOR_INFO[s][1]}"); ax.set_title(SENSOR_INFO[s][0], fontsize=10)
plt.tight_layout(); plt.savefig(plots / "trends.png", dpi=160); plt.close()

rul = train.groupby("unit").cycle.transform("max") - train.cycle
corr = train[USED].corrwith(rul).sort_values()
plt.figure(figsize=(7, 4))
plt.barh(corr.index, corr.values, color=np.where(corr > 0, "#167d7f", "#c45a12"))
plt.xlabel("Корреляция Пирсона с остаточным ресурсом"); plt.ylabel("Датчик")
plt.tight_layout(); plt.savefig(plots / "correlation.png", dpi=160); plt.close()
