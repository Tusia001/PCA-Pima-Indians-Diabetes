"""
Moduł przygotowania danych dla Pima Indians Diabetes Database:
- wczytanie pliku ARFF
- podział na ciąg uczący i testujący (ze stratyfikacją)
- obsługa biologicznie niemożliwych zer (imputacja medianą ze zbioru uczącego)
- świadome balansowanie klas (wyłącznie na zbiorze uczącym!)
"""

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.model_selection import train_test_split


FEATURE_NAMES_PL = {
    "preg": "Liczba ciąż",
    "plas": "Glukoza (2h OGTT)",
    "pres": "Ciśnienie rozkurczowe (mm Hg)",
    "skin": "Grubość fałdu skórnego (mm)",
    "insu": "Insulina (mu U/ml)",
    "mass": "BMI (kg/m^2)",
    "pedi": "Wskaźnik dziedziczności (pedigree)",
    "age": "Wiek (lata)",
}


def load_pima_arff(filepath) -> tuple[pd.DataFrame, pd.Series]:
    """Wczytuje plik .arff i zwraca (X, y), gdzie y: 0=tested_negative, 1=tested_positive."""
    data, meta = arff.loadarff(filepath)
    df = pd.DataFrame(data)

    # Dekodowanie etykiet bajtowych z formatu ARFF
    df["class"] = df["class"].apply(
        lambda v: v.decode("utf-8") if isinstance(v, bytes) else str(v)
    )
    y = df["class"].map({"tested_negative": 0, "tested_positive": 1}).astype(int)
    X = df.drop(columns=["class"]).astype(float)
    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Dzieli dane na ciąg uczący i testujący z zachowaniem proporcji klas (stratify)."""
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def impute_missing_zeros(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    zero_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """
    Zamienia wartości 0 w wybranych kolumnach na medianę wyznaczoną WYŁĄCZNIE
    na zbiorze uczącym (zapobiega wyciekowi danych ze zbioru testowego).
    """
    X_tr = X_train.copy()
    X_te = X_test.copy()
    medians = {}

    for col in zero_cols:
        if col not in X_tr.columns:
            continue
        non_zero = X_tr.loc[X_tr[col] != 0, col]
        median_val = float(non_zero.median())
        medians[col] = median_val

        X_tr.loc[X_tr[col] == 0, col] = median_val
        X_te.loc[X_te[col] == 0, col] = median_val

    return X_tr, X_te, medians


def _smote_numpy(
    X_min: np.ndarray, n_to_generate: int, k: int = 5, random_state: int = 42
) -> np.ndarray:
    """Prosta implementacja SMOTE w numpy: interpolacja między sąsiadami klasy mniejszościowej."""
    rng = np.random.default_rng(random_state)
    n_min = len(X_min)
    k = min(k, n_min - 1)

    # Odległości euklidesowe między próbkami klasy mniejszościowej
    dists = np.linalg.norm(X_min[:, None, :] - X_min[None, :, :], axis=2)
    np.fill_diagonal(dists, np.inf)
    nn_indices = np.argsort(dists, axis=1)[:, :k]

    synthetic = []
    for _ in range(n_to_generate):
        idx = rng.integers(0, n_min)
        neighbor_idx = rng.choice(nn_indices[idx])
        alpha = rng.random()
        diff = X_min[neighbor_idx] - X_min[idx]
        synthetic.append(X_min[idx] + alpha * diff)

    return np.array(synthetic, dtype=np.float64)


def balance_training_data(
    X_train: np.ndarray,
    y_train: np.ndarray,
    method: str = "oversample",
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Balansuje WYŁĄCZNIE zbiór uczący. Zbiór testowy musi pozostać niezbalansowany,
    aby odzwierciedlał rzeczywisty rozkład populacji!

    Dostępne metody:
    - 'none'        : bez balansowania (oryginalny rozkład ~65% / 35%)
    - 'oversample'  : losowe powielenie klasy mniejszościowej (Random Oversampling)
    - 'undersample' : losowe ograniczenie klasy większościowej (Random Undersampling)
    - 'smote_like'  : syntetyczne próbki klasy mniejszościowej (SMOTE)
    """
    X_arr = np.asarray(X_train, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=int)

    if method == "none":
        return X_arr, y_arr

    rng = np.random.default_rng(random_state)
    idx_neg = np.where(y_arr == 0)[0]
    idx_pos = np.where(y_arr == 1)[0]

    if method == "oversample":
        extra_pos = rng.choice(idx_pos, size=len(idx_neg) - len(idx_pos), replace=True)
        all_idx = np.concatenate([idx_neg, idx_pos, extra_pos])
    elif method == "undersample":
        kept_neg = rng.choice(idx_neg, size=len(idx_pos), replace=False)
        all_idx = np.concatenate([kept_neg, idx_pos])
    elif method == "smote_like":
        n_gen = len(idx_neg) - len(idx_pos)
        synth_X = _smote_numpy(X_arr[idx_pos], n_to_generate=n_gen, k=5, random_state=random_state)
        synth_y = np.ones(n_gen, dtype=int)
        X_bal = np.vstack([X_arr, synth_X])
        y_bal = np.concatenate([y_arr, synth_y])
        perm = rng.permutation(len(y_bal))
        return X_bal[perm], y_bal[perm]
    else:
        raise ValueError(f"Nieznana metoda balansowania: {method}")

    rng.shuffle(all_idx)
    return X_arr[all_idx], y_arr[all_idx]
