"""Загрузка данных, проверка входа, признаки и метрики."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SETTINGS = ["setting_1", "setting_2", "setting_3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle"] + SETTINGS + SENSORS
# постоянные или почти постоянные в обучающей выборке датчики исключены (см. eda.py)
USED = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]
WINDOW, RUL_CAP, ALARM = 30, 125, 30
THRESHOLD = 40  # тревога по прогнозу; выбран по кросс-валидации (полнота >= 0.95)

# обозначения и единицы: Saxena et al., 2008
SENSOR_INFO = {
    "s2": ("T24, температура за КНД", "°R"), "s3": ("T30, температура за КВД", "°R"),
    "s4": ("T50, температура за ТНД", "°R"), "s7": ("P30, давление за КВД", "psia"),
    "s8": ("Nf, частота вращения вентилятора", "об/мин"), "s9": ("Nc, частота вращения сердечника", "об/мин"),
    "s11": ("Ps30, статич. давление за КВД", "psia"), "s12": ("phi, расход топлива / Ps30", "pps/psi"),
    "s13": ("NRf, приведённая частота вентилятора", "об/мин"), "s14": ("NRc, приведённая частота сердечника", "об/мин"),
    "s15": ("BPR, степень двухконтурности", "—"), "s17": ("htBleed, энтальпия отбора", "—"),
    "s20": ("W31, отбор охлаждения ТВД", "lbm/s"), "s21": ("W32, отбор охлаждения ТНД", "lbm/s"),
}

def load(name):
    return pd.read_csv(RAW / name, sep=r"\s+", header=None, names=COLUMNS)

def validate(df):
    """Проверка истории одного двигателя перед прогнозом."""
    missing = [c for c in ["cycle"] + USED if c not in df.columns]
    if missing:
        raise ValueError(f"Нет обязательных столбцов: {missing}")
    if len(df) < WINDOW:
        raise ValueError(f"Слишком короткая история: {len(df)} циклов, нужно не меньше {WINDOW}")
    values = df[["cycle"] + USED].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(values.to_numpy(float)).all():
        raise ValueError("Во входных данных есть пропуски, нечисловые или бесконечные значения")
    if not (values["cycle"].diff().dropna() == 1).all():
        raise ValueError("Циклы должны идти подряд по возрастанию")

def features(df):
    """Признаки одного двигателя: по окну из WINDOW прошлых циклов (без заглядывания в будущее)."""
    x = df[USED].astype(float)
    t = np.arange(WINDOW) - (WINDOW - 1) / 2
    slope = x.rolling(WINDOW).apply(lambda v: np.dot(t, v) / np.dot(t, t), raw=True)
    out = pd.concat([x, x.rolling(WINDOW).mean().add_suffix("_mean"),
                     x.rolling(WINDOW).std().add_suffix("_std"), slope.add_suffix("_slope")], axis=1)
    out.insert(0, "cycle", df["cycle"])
    return out.dropna()

def dataset(df):
    """Признаки, целевая RUL (не выше RUL_CAP) и номер двигателя для обучающих траекторий."""
    X, y, g = [], [], []
    for unit, part in df.groupby("unit"):
        f = features(part)
        X.append(f)
        y.append(np.minimum(part["cycle"].max() - f["cycle"], RUL_CAP))
        g.append(np.full(len(f), unit))
    return pd.concat(X, ignore_index=True), np.concatenate(y), np.concatenate(g)

def nasa_score(y, p):
    """Оценка PHM08: завышение ресурса штрафуется сильнее занижения. Меньше — лучше."""
    d = np.asarray(p) - np.asarray(y)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13), np.exp(d / 10)) - 1))
