import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from preprocessing_utils import IQRCapper

SEED = 42
KELAS = ["Rendah", "Sedang", "Tinggi"]
TARGET = "difficulty_level"
NUM = ["age", "study_hours_per_week", "attendance_percent",
       "assignments_completed", "learning_platform_logins"]
KAT = ["gender"]


def buat_model(estimator=None):
    estimator = estimator or RandomForestClassifier(
        n_estimators=100, class_weight="balanced", random_state=SEED)
    prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("cap_iqr", IQRCapper(k=1.5)),
                          ("scaler", StandardScaler())]), NUM),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                                                   sparse_output=False))]), KAT),
    ])
    return Pipeline([("prep", prep), ("clf", estimator)])


def muat_data(path="dataset_final.csv"):
    df = pd.read_csv(path)
    df["kelas"] = df[TARGET].map(dict(enumerate(KELAS)))
    return df
