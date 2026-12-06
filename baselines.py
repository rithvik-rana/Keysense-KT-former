"""baselines.py - leakage-safe tabular baseline (Fadul et al. 2024 style).

Everything (imputer, scaler, MI feature selection, classifier) lives inside one sklearn
Pipeline, so it is fitted only on the training subjects of each fold.
"""
from functools import partial

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_gb_pipeline(k_features=20, seed=0):
    return Pipeline([
        ("variance", VarianceThreshold()),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("mi", SelectKBest(partial(mutual_info_classif, random_state=seed), k=k_features)),
        ("gb", GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                          subsample=0.8, random_state=seed)),
    ])


def run_gb_fold(X_train, y_train, X_test, seed=0):
    model = make_gb_pipeline(seed=seed)
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1]
