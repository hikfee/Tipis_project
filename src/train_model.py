"""Проверка по двигателям, сравнение моделей, финальный тест и сохранение модели."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import *

res = ROOT / "results"
X, y, groups = dataset(load("train_FD001.txt"))
models = {
    "Dummy (среднее)": DummyRegressor(),
    "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
    "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=10, max_features="sqrt",
                                           random_state=42, n_jobs=-1),
}
# 1) кросс-валидация только на train: двигатель целиком в одной части
cv = []
for name, m in models.items():
    r = cross_validate(m, X, y, groups=groups, cv=GroupKFold(5),
                       scoring=("neg_mean_absolute_error", "neg_root_mean_squared_error"))
    mae, rmse = -r["test_neg_mean_absolute_error"], -r["test_neg_root_mean_squared_error"]
    cv.append({"model": name, "MAE": mae.mean(), "MAE_std": mae.std(), "RMSE": rmse.mean()})
cv = pd.DataFrame(cv); cv.to_csv(res / "cv_metrics.csv", index=False); print(cv.round(2))
# демонстрация утечки: случайное деление строк
leak = -cross_validate(models["Random Forest"], X, y, cv=KFold(5, shuffle=True, random_state=42),
                       scoring="neg_mean_absolute_error")["test_score"].mean()
print("Random Forest, MAE при случайном делении строк (некорректно):", round(leak, 2))
pd.DataFrame([{"random_split_MAE": leak}]).to_csv(res / "leakage_check.csv", index=False)

# 2) официальный тест: один прогноз на двигатель по последнему циклу
test = load("test_FD001.txt")
X_test = pd.concat([features(p).tail(1) for _, p in test.groupby("unit")], ignore_index=True)
true = pd.read_csv(RAW / "RUL_FD001.txt", header=None)[0].to_numpy()
y_test = np.minimum(true, RUL_CAP)
rows, preds = [], pd.DataFrame({"unit": range(1, 101), "true_RUL": true, "true_RUL_capped": y_test})
for name, m in models.items():
    p = np.clip(m.fit(X, y).predict(X_test), 0, RUL_CAP); preds[name] = p
    rows.append({"model": name, "MAE": mean_absolute_error(y_test, p),
                 "RMSE": mean_squared_error(y_test, p) ** 0.5, "R2": r2_score(y_test, p),
                 "NASA_score": nasa_score(y_test, p)})
met = pd.DataFrame(rows); met.to_csv(res / "test_metrics.csv", index=False)
preds.to_csv(res / "test_predictions.csv", index=False); print(met.round(3))

p = preds["Random Forest"].to_numpy()
cm = confusion_matrix(y_test <= ALARM, p <= ALARM, labels=[False, True])
print("Тревога RUL<=30 [[TN, FP],[FN, TP]]:", cm.tolist())
for lo, hi in [(0, 30), (30, 80), (80, 126)]:
    k = (y_test > lo - (lo == 0)) & (y_test <= hi)
    print(f"RUL ({lo}; {hi}]: n={k.sum()}, MAE={np.abs(p - y_test)[k].mean():.1f}, смещение={(p - y_test)[k].mean():+.1f}")
print(preds.assign(err=p - y_test).sort_values("err", key=abs, ascending=False).head(5)[["unit", "true_RUL_capped", "Random Forest", "err"]])

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].scatter(y_test, p, c="#167d7f"); ax[0].plot([0, 125], [0, 125], "k--", lw=1)
ax[0].set_xlabel("Истинный RUL, циклы"); ax[0].set_ylabel("Прогноз RUL, циклы"); ax[0].set_title("Random Forest, 100 тестовых двигателей")
ax[1].bar(met.model, met.MAE, color=["#999999", "#5b8fb9", "#167d7f"]); ax[1].set_ylabel("MAE, циклы"); ax[1].set_xlabel("Модель")
for i, v in enumerate(met.MAE):
    ax[1].text(i, v + 0.4, f"{v:.1f}", ha="center")
plt.tight_layout(); plt.savefig(res / "plots" / "results.png", dpi=160); plt.close()

final = models["Random Forest"]  # уже обучена на всём train
joblib.dump({"model": final, "columns": list(X.columns), "window": WINDOW, "rul_cap": RUL_CAP},
            ROOT / "models" / "random_forest_rul.joblib", compress=3)

# 3) порог тревоги выбирается по out-of-fold прогнозам train, тест в выборе не участвует
from sklearn.model_selection import cross_val_predict
oof = cross_val_predict(final.__class__(**final.get_params()), X, y, groups=groups, cv=GroupKFold(5))
thr = []
for t in [30, 35, 40]:
    for part, yy, pp in [("train_CV", y, oof), ("test", y_test, p)]:
        a, b = yy <= ALARM, pp <= t
        thr.append({"threshold": t, "data": part, "recall": (a & b).sum() / a.sum(), "precision": (a & b).sum() / b.sum()})
thr = pd.DataFrame(thr); thr.to_csv(res / "thresholds.csv", index=False); print(thr.round(3))
print("MAE на тесте без ограничения истинного RUL:", round(mean_absolute_error(true, p), 2))
