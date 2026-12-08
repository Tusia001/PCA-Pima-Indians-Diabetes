"""
Plik konfiguracyjny z parametrami eksperymentu:
- ścieżki do danych i wyników
- parametry podziału na zbiór uczący i testujący
- parametry czyszczenia danych i balansowania klas
- parametry własnego algorytmu PCA
- parametry sieci neuronowej (MLP)
"""

from pathlib import Path

# Ścieżki
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset_37_diabetes.arff"
RESULTS_DIR = BASE_DIR / "results"

# Podział danych (ciąg uczący i testujący)
TEST_SIZE = 0.20          # 80% ciąg uczący (614), 20% ciąg testujący (154)
RANDOM_STATE = 42         # Powtarzalność wyników

# Czyszczenie danych: cechy, w których wartość 0 jest biologicznie niemożliwa
# (uwaga: 'preg' = liczba ciąż może legalnie wynosić 0, dlatego jej nie ruszamy!)
ZERO_AS_MISSING_COLS = ["plas", "pres", "skin", "insu", "mass"]
IMPUTE_ZEROS = True       # Imputacja medianą wyznaczoną TYLKO na zbiorze uczącym

# Balansowanie klas (stosowane WYŁĄCZNIE na zbiorze uczącym!)
# Dostępne opcje: "none", "oversample", "undersample", "smote_like"
BALANCE_METHOD = "oversample"

# Parametry własnego algorytmu PCA (pca_custom.py)
PCA_STANDARDIZE = True    # Standaryzacja Z-score przed PCA (różne skale cech)
# Liczba składowych lub próg wyjaśnionej wariancji (np. 0.90 = min. 90% wariancji, lub int np. 5)
PCA_N_COMPONENTS = 5      # 5 z 8 składowych zachowuje ~88-90% wariancji (sprawdzane eksperymentalnie)

# Parametry sieci neuronowej (MLP - wielowarstwowy perceptron)
NN_CONFIG = {
    "hidden_layer_sizes": (16, 8),   # 2 warstwy ukryte: 16 i 8 neuronów
    "activation": "relu",            # Funkcja aktywacji ReLU w warstwach ukrytych
    "solver": "adam",                # Optymalizator Adam
    "alpha": 0.01,                   # Regularyzacja L2 (przeciw przeuczeniu na małym zbiorze)
    "learning_rate_init": 0.001,     # Początkowy współczynnik uczenia
    "max_iter": 1000,                # Maksymalna liczba epok
    "early_stopping": True,          # Wczesne zatrzymanie na podstawie zbioru walidacyjnego (15%)
    "validation_fraction": 0.15,
    "n_iter_no_change": 25,
    "random_state": RANDOM_STATE,
}

# Warianty architektur sieci do porównania w eksperymencie
NN_ARCHITECTURES_TO_COMPARE = [
    (8,),
    (16,),
    (16, 8),
    (32, 16),
    (64, 32, 16),
]
