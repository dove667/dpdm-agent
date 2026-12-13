"""Predict class IDs for a common historical table and query matrix."""

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def load_limix(checkpoint):
    import ldm_limix
    import torch

    config = (
        Path(ldm_limix.__file__).parent / "config" / "cls_default_noretrieval_v2.json"
    )
    if len(json.loads(config.read_text())["pipelines"]) != 32:
        raise RuntimeError("Expected 32 inference pipelines")
    return ldm_limix.LimiXPredictor(
        device=torch.device("cuda"),
        model_path=str(checkpoint),
        inference_config=str(config),
    )


def predict(model, train, labels, query):
    classes, y = np.unique(labels, return_inverse=True)
    majority = classes[np.bincount(y).argmax()]
    constant = np.full(len(query), majority)
    methods = {
        "knn": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=min(5, len(y)))
        ),
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "xgboost": XGBClassifier(
            n_estimators=100, max_depth=3, n_jobs=2, random_state=0
        ),
    }
    yield "majority", constant
    for name, estimator in methods.items():
        if len(classes) == 1:
            yield name, constant
        else:
            yield name, classes[estimator.fit(train, y).predict(query).astype(int)]
    if len(classes) == 1:
        yield "dpdm", constant
        return
    scores = np.asarray(model.predict(train, y, query, task_type="Classification"))
    if scores.shape != (len(query), len(classes)) or not np.isfinite(scores).all():
        raise ValueError("Invalid LimiX output")
    yield "dpdm", classes[scores.argmax(axis=1)]
