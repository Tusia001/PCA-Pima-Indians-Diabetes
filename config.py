# plik konfiguracyjny z parametrami eksperymentu
from pathlib import Path

# ścieżki
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset_37_diabetes.arff"
RESULTS_DIR = BASE_DIR / "results"

# podział danych
TEST_SIZE = 0.20          # 80% ciąg uczący (614), 20% ciąg testujący (154)
RANDOM_STATE = 42         # powtarzalność wyników

# czyszczenie danych - cechy, w których wartość 0 jest biologicznie niemożliwa
# 'preg' = liczba ciąż może legalnie wynosić 0
ZERO_AS_MISSING_COLS = ["plas", "pres", "skin", "insu", "mass"]
IMPUTE_ZEROS = True       # imputacja medianą wyznaczoną tylko na zbiorze uczącym

# balansowanie klas (stosowane tylko na zbiorze uczącym)
# dostępne: "none", "oversample", "undersample", "smote_like"
BALANCE_METHOD = "oversample"

# parametry algorytmu PCA 
PCA_STANDARDIZE = True    # standaryzacja Z-score przed PCA (różne skale cech)
# liczba składowych lub próg wyjaśnionej wariancji (np. 0.90 = min. 90% wariancji, lub int np. 5)
PCA_N_COMPONENTS = 5      # 5 z 8 składowych zachowuje ~88-90% wariancji (sprawdzane eksperymentalnie)

# parametry sieci neuronowej (MLP - wielowarstwowy perceptron)
NN_CONFIG = {
    "hidden_layer_sizes": (16, 8),   # 2 warstwy ukryte: 16 i 8 neuronów
    "activation": "relu",            # funkcja aktywacji ReLU w warstwach ukrytych
    "solver": "adam",                # optymalizator Adam
    "alpha": 0.01,                   # regularyzacja L2 (przeciw przeuczeniu na małym zbiorze)
    "learning_rate_init": 0.001,     # początkowy współczynnik uczenia
    "max_iter": 1000,                # maksymalna liczba epok
    "early_stopping": True,          # wczesne zatrzymanie na podstawie zbioru walidacyjnego (15%)
    "validation_fraction": 0.15,
    "n_iter_no_change": 25,
    "random_state": RANDOM_STATE,
}

# warianty architektur sieci do porównania w eksperymencie
NN_ARCHITECTURES_TO_COMPARE = [
    (8,),
    (16,),
    (16, 8),
    (32, 16),
    (64, 32, 16),
]
