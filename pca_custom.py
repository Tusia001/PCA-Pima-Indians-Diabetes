"""
Własna implementacja algorytmu PCA (Principal Component Analysis)
oparta na notebooku PCA.ipynb (numpy: centrowanie/standaryzacja,
macierz kowariancji, np.linalg.eigh, sortowanie wartości własnych,
wybór k głównych składowych i projekcja).
"""

import numpy as np


class CustomPCA:
    """
    Własna implementacja PCA (bez użycia sklearn.decomposition.PCA).

    Parametry
    ---------
    n_components : int, float lub None
        - int >= 1: dokładna liczba głównych składowych do zachowania.
        - float (0 < n_components < 1): minimalny skumulowany udział
          wyjaśnionej wariancji (np. 0.90 oznacza >= 90% wariancji).
        - None: zachowuje wszystkie składowe.
    standardize : bool, domyślnie True
        Czy oprócz centrowania (odjęcia średniej) przeskalować cechy przez
        odchylenie standardowe (standaryzacja Z-score).
        Niezbędne, gdy cechy mają różne jednostki i skale (jak w Pima Diabetes).
    """

    def __init__(self, n_components=None, standardize=True):
        self.n_components = n_components
        self.standardize = standardize

        # Parametry wyznaczane wyłącznie na zbiorze uczącym (fit)
        self.mean_ = None
        self.std_ = None
        self.covariance_matrix_ = None
        self.eigenvalues_ = None
        self.eigenvectors_ = None
        self.explained_variance_ratio_ = None
        self.cumulative_variance_ratio_ = None
        self.n_components_ = None
        self.components_ = None  # macierz projekcji W_k (n_features x k)

    def fit(self, X: np.ndarray) -> "CustomPCA":
        """Wyznacza parametry PCA wyłącznie na podstawie macierzy X (zbiór uczący)."""
        X = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X.shape

        # 1. Średnia każdej cechy i centrowanie (jak w PCA.ipynb)
        self.mean_ = np.mean(X, axis=0)
        X_norm = X - self.mean_

        # 2. Opcjonalna standaryzacja (kluczowa dla cech o różnych skalach)
        if self.standardize:
            self.std_ = np.std(X, axis=0, ddof=1)
            # Zabezpieczenie przed dzieleniem przez 0 dla cech stałych
            self.std_ = np.where(self.std_ == 0, 1.0, self.std_)
            X_norm = X_norm / self.std_
        else:
            self.std_ = np.ones(n_features, dtype=np.float64)

        # 3. Macierz kowariancji: (X^T @ X) / (n - 1) (odpowiednik np.cov(..., rowvar=False))
        self.covariance_matrix_ = (X_norm.T @ X_norm) / (n_samples - 1)

        # 4. Wartości własne i wektory własne macierzy symetrycznej (eigh)
        eigenvalues, eigenvectors = np.linalg.eigh(self.covariance_matrix_)

        # 5. Sortowanie malejąco według wartości własnych
        # (Poprawka względem PCA.ipynb, gdzie przy W_2 wzięto nieposortowane eigenvectors[:, :2])
        order = np.argsort(eigenvalues)[::-1]
        self.eigenvalues_ = eigenvalues[order]
        self.eigenvectors_ = eigenvectors[:, order]

        # 6. Udział wyjaśnianej wariancji
        total_var = np.sum(self.eigenvalues_)
        self.explained_variance_ratio_ = self.eigenvalues_ / total_var
        self.cumulative_variance_ratio_ = np.cumsum(self.explained_variance_ratio_)

        # 7. Wybór liczby składowych k
        if self.n_components is None:
            k = n_features
        elif isinstance(self.n_components, float) and 0 < self.n_components < 1:
            k = int(np.searchsorted(self.cumulative_variance_ratio_, self.n_components) + 1)
            k = min(k, n_features)
        else:
            k = int(self.n_components)
            if not (1 <= k <= n_features):
                raise ValueError(f"n_components={k} musi być z zakresu [1, {n_features}].")

        self.n_components_ = k
        self.components_ = self.eigenvectors_[:, :k]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Rzutuje dane X na wybrane główne składowe (używając średniej i std ze zbioru uczącego)."""
        if self.components_ is None:
            raise RuntimeError("Najpierw wywołaj metodę fit(X_train).")

        X = np.asarray(X, dtype=np.float64)
        X_norm = (X - self.mean_) / self.std_
        return X_norm @ self.components_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Dopasowuje PCA do X i zwraca przetransformowaną macierz."""
        return self.fit(X).transform(X)
