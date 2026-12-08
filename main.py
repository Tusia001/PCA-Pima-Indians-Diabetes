"""
Główny skrypt uruchomieniowy:
1. Wczytanie i analiza zbioru Pima Indians Diabetes Database
2. Podział na ciąg uczący i testujący + czyszczenie biologicznie niemożliwych zer
3. Zastosowanie własnego algorytmu PCA (pca_custom.py)
4. Eksperymenty: balansowanie klas, dobór liczby składowych PCA, dobór architektury sieci MLP
5. Zapis wykresów i podsumowania wyników do folderu results/
"""

import matplotlib
matplotlib.use("Agg")  # Tryb bezokienkowy do zapisu wykresów
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from data_preprocessing import (
    balance_training_data,
    impute_missing_zeros,
    load_pima_arff,
    split_data,
)
from neural_network import compare_architectures, evaluate_model, train_mlp
from pca_custom import CustomPCA


def plot_pca_variance(pca: CustomPCA, save_path):
    """Zapisuje wykres udziału wyjaśnianej wariancji i wariancji skumulowanej."""
    n = len(pca.explained_variance_ratio_)
    xs = range(1, n + 1)

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.bar(xs, pca.explained_variance_ratio_ * 100, alpha=0.75, label="Udział pojedynczej składowej")
    ax1.plot(xs, pca.cumulative_variance_ratio_ * 100, color="crimson", marker="o", linewidth=2, label="Wariancja skumulowana")
    ax1.axhline(85, color="gray", linestyle="--", linewidth=1, label="Próg 85%")
    ax1.set_xlabel("Główna składowa (PC)")
    ax1.set_ylabel("Wyjaśniona wariancja (%)")
    ax1.set_title("Własne PCA — wyjaśniona wariancja (Pima Indians Diabetes)")
    ax1.set_xticks(list(xs))
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="center right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_pca_2d(X_pca: np.ndarray, y: np.ndarray, save_path):
    """Zapisuje rzut danych na dwie pierwsze główne składowe (PC1 vs PC2)."""
    plt.figure(figsize=(8, 6))
    for label, name, color in [(0, "Zdrowa (tested_negative)", "steelblue"), (1, "Cukrzyca (tested_positive)", "tomato")]:
        mask = y == label
        plt.scatter(X_pca[mask, 0], X_pca[mask, 1], alpha=0.65, label=name, c=color, edgecolors="k", linewidth=0.3)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Projekcja zbioru uczącego na pierwsze dwie składowe (PC1, PC2)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_loss_curve(loss_curve: list[float], save_path):
    """Zapisuje krzywą funkcji straty podczas uczenia sieci MLP."""
    plt.figure(figsize=(8, 4.5))
    plt.plot(loss_curve, linewidth=2, color="darkgreen")
    plt.xlabel("Epoka")
    plt.ylabel("Strata (Cross-Entropy Loss)")
    plt.title("Przebieg uczenia sieci neuronowej MLP (zbiór po PCA)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Wczytanie danych
    X, y = load_pima_arff(config.DATA_PATH)
    print("=== 1. DANE WEJŚCIOWE: Pima Indians Diabetes ===")
    print(f"Liczba próbek: {X.shape[0]}, liczba cech: {X.shape[1]}")
    print(f"Rozkład klas: negative={int((y == 0).sum())} ({(y == 0).mean()*100:.1f}%), "
          f"positive={int((y == 1).sum())} ({(y == 1).mean()*100:.1f}%)")

    zero_counts = {col: int((X[col] == 0).sum()) for col in config.ZERO_AS_MISSING_COLS}
    print(f"Liczba zer traktowanych jako braki danych: {zero_counts}\n")

    # 2. Podział na ciąg uczący i testujący
    X_train_df, X_test_df, y_train, y_test = split_data(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
    print("=== 2. PODZIAŁ UCZĄCY / TESTUJĄCY ===")
    print(f"Ciąg uczący: {len(X_train_df)} próbek (positive={int((y_train == 1).sum())})")
    print(f"Ciąg testujący: {len(X_test_df)} próbek (positive={int((y_test == 1).sum())})\n")

    # 3. Imputacja biologicznie niemożliwych zer
    if config.IMPUTE_ZEROS:
        X_train_df, X_test_df, medians = impute_missing_zeros(
            X_train_df, X_test_df, config.ZERO_AS_MISSING_COLS
        )
        print("Imputacja zer medianami ze zbioru uczącego:", {k: round(v, 2) for k, v in medians.items()}, "\n")

    # 4. Własny algorytm PCA (fit WYŁĄCZNIE na zbiorze uczącym!)
    pca_full = CustomPCA(n_components=None, standardize=config.PCA_STANDARDIZE)
    X_train_pca_full = pca_full.fit_transform(X_train_df.values)
    X_test_pca_full = pca_full.transform(X_test_df.values)

    print("=== 3. ANALIZA PCA (WŁASNA IMPLEMENTACJA) ===")
    pca_table = pd.DataFrame({
        "Składowa": [f"PC{i+1}" for i in range(len(pca_full.eigenvalues_))],
        "Wartość własna": np.round(pca_full.eigenvalues_, 4),
        "Udział (%)": np.round(pca_full.explained_variance_ratio_ * 100, 2),
        "Skumulowany (%)": np.round(pca_full.cumulative_variance_ratio_ * 100, 2),
    })
    print(pca_table.to_string(index=False))

    loadings = pd.DataFrame(
        np.round(pca_full.eigenvectors_[:, :config.PCA_N_COMPONENTS], 3),
        index=X.columns,
        columns=[f"PC{i+1}" for i in range(config.PCA_N_COMPONENTS)],
    )
    print("\nŁadunki (współczynniki) głównych składowych:")
    print(loadings.to_string(), "\n")

    plot_pca_variance(pca_full, config.RESULTS_DIR / "pca_variance.png")
    plot_pca_2d(X_train_pca_full, y_train.values, config.RESULTS_DIR / "pca_2d_projection.png")

    # Redukcja do wybranej liczby składowych k
    k = config.PCA_N_COMPONENTS
    X_train_pca = X_train_pca_full[:, :k]
    X_test_pca = X_test_pca_full[:, :k]

    # 5. Eksperyment: porównanie metod balansowania (na k składowych)
    print(f"=== 4. PORÓWNANIE BALANSOWANIA KLAS (PCA k={k}, MLP {config.NN_CONFIG['hidden_layer_sizes']}) ===")
    bal_rows = []
    for method in ["none", "oversample", "undersample", "smote_like"]:
        X_bal, y_bal = balance_training_data(
            X_train_pca, y_train.values, method=method, random_state=config.RANDOM_STATE
        )
        model = train_mlp(X_bal, y_bal, config.NN_CONFIG)
        m = evaluate_model(model, X_test_pca, y_test.values)
        bal_rows.append({
            "Metoda": method,
            "Próbki train": len(y_bal),
            "Accuracy": round(m["accuracy"], 4),
            "Precision": round(m["precision"], 4),
            "Recall": round(m["recall"], 4),
            "F1": round(m["f1"], 4),
            "ROC-AUC": round(m["roc_auc"], 4),
        })
    print(pd.DataFrame(bal_rows).to_string(index=False), "\n")

    # Docelowe balansowanie ze zbioru konfiguracyjnego
    X_train_bal, y_train_bal = balance_training_data(
        X_train_pca, y_train.values, method=config.BALANCE_METHOD, random_state=config.RANDOM_STATE
    )

    # 6. Eksperyment: wpływ liczby składowych PCA (k = 2..8) na jakość sieci
    print(f"=== 5. PORÓWNANIE LICZBY SKŁADOWYCH PCA (metoda={config.BALANCE_METHOD}) ===")
    k_rows = []
    for k_val in range(2, X.shape[1] + 1):
        X_tr_k, y_tr_k = balance_training_data(
            X_train_pca_full[:, :k_val], y_train.values, method=config.BALANCE_METHOD, random_state=config.RANDOM_STATE
        )
        model_k = train_mlp(X_tr_k, y_tr_k, config.NN_CONFIG)
        m_k = evaluate_model(model_k, X_test_pca_full[:, :k_val], y_test.values)
        k_rows.append({
            "k": k_val,
            "Wariancja (%)": round(pca_full.cumulative_variance_ratio_[k_val - 1] * 100, 2),
            "Accuracy": round(m_k["accuracy"], 4),
            "Recall": round(m_k["recall"], 4),
            "F1": round(m_k["f1"], 4),
            "ROC-AUC": round(m_k["roc_auc"], 4),
        })
    print(pd.DataFrame(k_rows).to_string(index=False), "\n")

    # 7. Eksperyment: porównanie architektur sieci neuronowej
    print(f"=== 6. PORÓWNANIE ARCHITEKTUR SIECI NEURONOWEJ (k={k}, metoda={config.BALANCE_METHOD}) ===")
    arch_results = compare_architectures(
        X_train_bal, y_train_bal, X_test_pca, y_test.values,
        config.NN_CONFIG, config.NN_ARCHITECTURES_TO_COMPARE
    )
    arch_rows = [{
        "Warstwy ukryte": str(r["architecture"]),
        "Epoki": r["n_iter"],
        "Accuracy": round(r["accuracy"], 4),
        "Precision": round(r["precision"], 4),
        "Recall": round(r["recall"], 4),
        "F1": round(r["f1"], 4),
        "ROC-AUC": round(r["roc_auc"], 4),
    } for r in arch_results]
    print(pd.DataFrame(arch_rows).to_string(index=False), "\n")

    # 8. Model końcowy dla parametrów z config.py
    final_model = train_mlp(X_train_bal, y_train_bal, config.NN_CONFIG)
    final_metrics = evaluate_model(final_model, X_test_pca, y_test.values)
    plot_loss_curve(final_metrics["loss_curve"], config.RESULTS_DIR / "nn_loss_curve.png")

    train_bal_acc = final_model.score(X_train_bal, y_train_bal)
    train_orig_acc = final_model.score(X_train_pca, y_train.values)
    cm = final_metrics["confusion_matrix"]
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    correct_test = int(tn + tp)
    total_test = len(y_test)

    print("=== 7. WYNIK KOŃCOWY (KONFIGURACJA Z config.py) ===")
    print(f"PCA: k={k} składowych ({pca_full.cumulative_variance_ratio_[k-1]*100:.2f}% wariancji)")
    print(f"Balansowanie: {config.BALANCE_METHOD} -> {len(y_train_bal)} próbek uczących")
    print(f"Sieć MLP: warstwy={config.NN_CONFIG['hidden_layer_sizes']}, epoki={final_metrics['n_iter']}")
    print(f"\n--- Stopień wyuczenia modelu ---")
    print(f"Train Accuracy (zbalansowany, {len(y_train_bal)} próbek): {train_bal_acc*100:.2f}%")
    print(f"Train Accuracy (oryginalny, {len(y_train)} próbek):   {train_orig_acc*100:.2f}%")
    print(f"Test Accuracy  (testowy, {total_test} próbek):      {final_metrics['accuracy']*100:.2f}% ({correct_test}/{total_test} poprawnych)")
    print(f"Różnica train (oryg.) - test:              {(train_orig_acc - final_metrics['accuracy'])*100:.2f} p.p.")
    print(f"\n--- Szczegółowe metryki na zbiorze testującym ---")
    print(f"Recall (czułość - wykrywalność chorych):   {final_metrics['recall']*100:.2f}% ({tp}/{tp+fn})")
    print(f"Specificity (swoistość - zdrowi):          {specificity*100:.2f}% ({tn}/{tn+fp})")
    print(f"Precision (precyzja):                      {final_metrics['precision']*100:.2f}%")
    print(f"F1-score:                                  {final_metrics['f1']*100:.2f}%")
    print(f"ROC-AUC:                                   {final_metrics['roc_auc']*100:.2f}%")
    print("\nMacierz pomyłek (Confusion Matrix):")
    print(cm)
    print(f"\nWykresy zapisano w: {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
