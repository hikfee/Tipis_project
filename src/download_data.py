"""Скачивает FD001 из зеркала набора NASA C-MAPSS, если файлов нет."""
from urllib.request import urlretrieve
from common import RAW

BASE = "https://raw.githubusercontent.com/edwardzjl/CMAPSSData/master/"
RAW.mkdir(parents=True, exist_ok=True)
for name in ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"]:
    if not (RAW / name).exists():
        urlretrieve(BASE + name, RAW / name)
    print(name, (RAW / name).stat().st_size, "байт")
