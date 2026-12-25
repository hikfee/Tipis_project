"""Применение сохранённой модели к отложенным двигателям и проверка некорректного входа."""
import joblib
import numpy as np
import pandas as pd
from common import *

bundle = joblib.load(ROOT / "models" / "random_forest_rul.joblib")

def predict(history):
    validate(history)
    x = features(history).tail(1)[bundle["columns"]]
    return float(np.clip(bundle["model"].predict(x)[0], 0, bundle["rul_cap"]))

test = load("test_FD001.txt")
true = pd.read_csv(RAW / "RUL_FD001.txt", header=None)[0]
pred = pd.read_csv(ROOT / "results" / "test_predictions.csv")
err = (pred["Random Forest"] - pred["true_RUL_capped"]).abs()
near = pred[pred.true_RUL <= ALARM]
# намеренно выбраны удачный (близкий к отказу) и самый неудачный примеры
for unit in [int(near.unit.loc[err[near.index].idxmin()]), int(pred.unit[err.idxmax()])]:
    p = predict(test[test.unit == unit])
    action = "запланировать осмотр" if p <= THRESHOLD else "продолжить мониторинг"
    print(f"Двигатель {unit}: прогноз {p:.0f}, истинный RUL {true[unit-1]} циклов -> {action}")

good = test[test.unit == 1]
bad_cases = {
    "короткая история": good.head(10),
    "нет столбца s4": good.drop(columns="s4"),
    "пропуск в s11": good.assign(s11=good.s11.where(good.cycle != 5)),
}
for name, data in bad_cases.items():
    try:
        predict(data)
    except ValueError as e:
        print(f"[{name}] отклонено: {e}")
