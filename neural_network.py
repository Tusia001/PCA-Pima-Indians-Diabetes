"""
Moduł sieci neuronowej (MLP - Multi-Layer Perceptron) do klasyfikacji cukrzycy
na danych po redukcji wymiarów własnym algorytmem PCA.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier


def train_mlp(X_train: np.ndarray, y_train: np.ndarray, nn_config: dict) -> MLPClassifier:
    """Tworzy i uczy sieć neuronową MLPClassifier z podaną konfiguracją."""
    model = MLPClassifier(**nn_config)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model: MLPClassifier, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Oblicza zestaw metryk klasyfikacji na zbiorze testującym."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "n_iter": model.n_iter_,
        "loss_curve": model.loss_curve_,
    }


def compare_architectures(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    base_config: dict,
    architectures: list[tuple[int, ...]],
) -> list[dict]:
    """Porównuje różne liczby warstw i neuronów przy tych samych danych."""
    results = []
    for arch in architectures:
        cfg = dict(base_config)
        cfg["hidden_layer_sizes"] = arch
        model = train_mlp(X_train, y_train, cfg)
        metrics = evaluate_model(model, X_test, y_test)
        metrics["architecture"] = arch
        results.append(metrics)
    return results
