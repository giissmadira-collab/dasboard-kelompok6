# Menghitung metrik CV untuk model_meta.json (dijalankan sekali; hasilnya dibaca app.py)
import json
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import recall_score
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_validate)
from model_utils import *

df = muat_data(); X = df[NUM + KAT]; y = df[TARGET]
cv = RepeatedStratifiedKFold(n_splits=3, n_repeats=10, random_state=SEED)
sk = ["accuracy", "balanced_accuracy", "f1_macro"]
hasil = {}
for nama, est in {"Baseline (kelas mayoritas)": DummyClassifier(strategy="most_frequent"),
                  "Random Forest": None}.items():
    r = cross_validate(buat_model(est), X, y, cv=cv, scoring=sk)
    hasil[nama] = {m: float(r[f"test_{m}"].mean()) for m in sk}
    hasil[nama]["f1_macro_std"] = float(r["test_f1_macro"].std())
oof = cross_val_predict(buat_model(), X, y, cv=StratifiedKFold(3, shuffle=True, random_state=SEED))
hasil["recall_tinggi_oof"] = float(recall_score(y, oof, labels=[2], average=None)[0])
json.dump(hasil, open("model_meta.json", "w"), indent=2)
print(json.dumps(hasil, indent=2))
