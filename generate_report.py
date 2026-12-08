"""
Generator profesjonalnego sprawozdania w formacie .docx
na podstawie rzeczywistych wyników eksperymentu z main.py oraz wykresów z results/.
"""

from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
OUTPUT_DOCX = BASE_DIR / "Sprawozdanie_PCA_Pima_Diabetes.docx"


def set_cell_shading(cell, color_hex: str):
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), color_hex)
    cell._tc.get_or_add_tcPr().append(shading)


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]], col_widths=None):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    # Nagłówek
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = ""
        p = hdr_cells[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(h)
        run.bold = True
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(255, 255, 255)
        set_cell_shading(hdr_cells[i], "1F4E79")

    # Wiersze danych
    for r_idx, row in enumerate(rows):
        row_cells = table.rows[r_idx + 1].cells
        bg = "F2F6FA" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row):
            row_cells[c_idx].text = ""
            p = row_cells[c_idx].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(val))
            run.font.size = Pt(9.5)
            set_cell_shading(row_cells[c_idx], bg)

    if col_widths:
        for row in table.rows:
            for idx, width in enumerate(col_widths):
                row.cells[idx].width = Inches(width)

    doc.add_paragraph()
    return table


def add_bullet(doc: Document, bold_prefix: str, text: str):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(4)
    if bold_prefix:
        r1 = p.add_run(bold_prefix)
        r1.bold = True
    p.add_run(text)
    return p


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 5.8):
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p_cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(9.5)
    r.font.color.rgb = RGBColor(80, 80, 80)


def build_report():
    doc = Document()

    # Marginesy i domyślna czcionka
    for section in doc.sections:
        section.top_margin = Inches(0.85)
        section.bottom_margin = Inches(0.85)
        section.left_margin = Inches(0.9)
        section.right_margin = Inches(0.9)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)
    normal_style.paragraph_format.line_spacing = 1.15
    normal_style.paragraph_format.space_after = Pt(6)

    # Tytuł
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_run = title_p.add_run(
        "Sprawozdanie z zadania 1\n"
        "Zastosowanie własnego algorytmu PCA oraz sieci neuronowej\n"
        "w problemie Pima Indians Diabetes Database"
    )
    title_run.bold = True
    title_run.font.size = Pt(16)
    title_run.font.color.rgb = RGBColor(31, 78, 121)

    sub_p = doc.add_paragraph()
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub_run = sub_p.add_run("Analiza danych, redukcja wymiarowości, balansowanie klas i klasyfikacja MLP")
    sub_run.italic = True
    sub_run.font.size = Pt(11)
    sub_run.font.color.rgb = RGBColor(90, 90, 90)
    doc.add_paragraph()

    # 1. Cel zadania
    doc.add_heading("1. Cel i zakres zadania", level=1)
    doc.add_paragraph(
        "Celem zadania było rozwiązanie problemu binarnej klasyfikacji cukrzycy na podstawie zbioru "
        "Pima Indians Diabetes Database (OpenML ID: 37, plik dataset_37_diabetes.arff) z wykorzystaniem "
        "własnoręcznie zaimplementowanego algorytmu analizy głównych składowych (PCA) oraz wielowarstwowej "
        "sieci neuronowej (MLP). Szczególny nacisk położono na świadome decyzje na każdym etapie przetwarzania "
        "danych: przygotowanie cech wejściowych, wybór liczby składowych PCA, podział na ciąg uczący i testujący, "
        "balansowanie klas oraz dobór architektury sieci."
    )

    # 2. Charakterystyka danych i przygotowanie wejść
    doc.add_heading("2. Charakterystyka zbioru danych i przygotowanie wejść", level=1)
    doc.add_paragraph(
        "Zbiór zawiera 768 obserwacji (kobiet pochodzenia Pima w wieku co najmniej 21 lat) opisanych przez "
        "8 cech numerycznych oraz zmienną docelową class przyjmującą dwie wartości: tested_negative (500 przypadków, "
        "65.1%) oraz tested_positive (268 przypadków, 34.9%)."
    )

    add_styled_table(
        doc,
        ["Cecha", "Opis medyczny", "Skala / jednostka", "Zera w danych", "Decyzja projektowa"],
        [
            ["preg", "Liczba przebytych ciąż", "szt. (0–17)", "111", "Zachowano (0 jest wartością poprawną)"],
            ["plas", "Stężenie glukozy (2h OGTT)", "mg/dl", "5", "Imputacja medianą ze zbioru uczącego"],
            ["pres", "Ciśnienie rozkurczowe krwi", "mm Hg", "35", "Imputacja medianą ze zbioru uczącego"],
            ["skin", "Grubość fałdu skórnego", "mm", "227", "Imputacja medianą ze zbioru uczącego"],
            ["insu", "Poziom insuliny (2h)", "mu U/ml", "374", "Imputacja medianą ze zbioru uczącego"],
            ["mass", "Wskaźnik masy ciała (BMI)", "kg/m^2", "11", "Imputacja medianą ze zbioru uczącego"],
            ["pedi", "Wskaźnik dziedziczności cukrzycy", "bezwymiarowy", "0", "Bez zmian"],
            ["age", "Wiek pacjentki", "lata", "0", "Bez zmian"],
        ],
    )

    doc.add_paragraph("Kluczowe decyzje dotyczące danych wejściowych:")
    add_bullet(
        doc,
        "Obsługa biologicznie niemożliwych zer: ",
        "W danych medycznych wartość 0 dla glukozy, ciśnienia krwi, grubości fałdu skórnego, insuliny czy BMI "
        "oznacza w rzeczywistości brak pomiaru (szczególnie w insu — aż 374 zera, oraz skin — 227 zer). "
        "Zastąpiono je medianą (odporną na wartości odstające), wyznaczoną wyłącznie na zbiorze uczącym: "
        "plas=117.0, pres=72.0, skin=29.0, insu=125.0, mass=32.4."
    )
    add_bullet(
        doc,
        "Standaryzacja Z-score przed PCA: ",
        "Cechy mają skrajnie różne skale i jednostki (np. odchylenie standardowe insuliny wynosi ok. 115.2, "
        "podczas gdy wskaźnika dziedziczności pedi ok. 0.3). Samo centrowanie danych (wystarczające dla zbioru Iris) "
        "spowodowałoby zdominowanie pierwszej składowej przez insulinę i glukozę. Dlatego zastosowano standaryzację "
        "X_norm = (X - mean) / std."
    )
    add_bullet(
        doc,
        "Brak wycieku danych (data leakage): ",
        "Wszystkie statystyki (mediany do imputacji, średnie i odchylenia do standaryzacji, wektory własne PCA) "
        "są wyliczane wyłącznie na ciągu uczącym, a następnie aplikowane do ciągu testującego."
    )

    # 3. Podział na ciąg uczący i testujący
    doc.add_heading("3. Podział na ciąg uczący i testujący", level=1)
    doc.add_paragraph(
        "Zbiór podzielono w proporcji 80% / 20% z użyciem stratyfikacji (stratify=y), aby zachować identyczny "
        "udział klasy pozytywnej (34.9%) w obu podzbiorach:"
    )
    add_bullet(doc, "Ciąg uczący: ", "614 próbek (400 negatywnych, 214 pozytywnych).")
    add_bullet(doc, "Ciąg testujący: ", "154 próbki (100 negatywnych, 54 pozytywne).")
    doc.add_paragraph(
        "Zbiór testujący pozostaje całkowicie odizolowany podczas doboru parametrów PCA oraz podczas balansowania klas, "
        "dzięki czemu uzyskane metryki rzetelnie odzwierciedlają zdolność generalizacji modelu."
    )

    # 4. Własny algorytm PCA i redukcja wymiarowości
    doc.add_heading("4. Własny algorytm PCA i wybór redukcji wymiarowości", level=1)
    doc.add_paragraph(
        "Algorytm PCA został zaimplementowany od podstaw w module pca_custom.py (klasa CustomPCA) na bazie "
        "wcześniejszego notebooka PCA.ipynb, z wykorzystaniem wyłącznie biblioteki NumPy:"
    )
    add_bullet(doc, "Krok 1 (Centrowanie i standaryzacja): ", "X_norm = (X - mean_train) / std_train.")
    add_bullet(doc, "Krok 2 (Macierz kowariancji): ", "C = (X_norm.T @ X_norm) / (n - 1). Po standaryzacji jest to równoważne macierzy korelacji cech.")
    add_bullet(doc, "Krok 3 (Rozkład własny): ", "Wyznaczenie wartości i wektorów własnych macierzy symetrycznej za pomocą np.linalg.eigh(C).")
    add_bullet(
        doc,
        "Krok 4 (Sortowanie malejące — istotna poprawka): ",
        "Funkcja np.linalg.eigh zwraca wartości własne w kolejności rosnącej. W pierwotnym notebooku (PCA.ipynb) "
        "przy projekcji omyłkowo pobrano eigenvectors[:, :2] zamiast posortowanych eigenvectors_sorted[:, :2]. "
        "W klasie CustomPCA wektory własne są zawsze sortowane malejąco według wartości własnych."
    )
    add_bullet(doc, "Krok 5 (Projekcja): ", "Wybór k pierwszych kolumn macierzy W_k i rzutowanie danych: Z = X_norm @ W_k.")

    add_styled_table(
        doc,
        ["Składowa", "Wartość własna", "Udział wariancji (%)", "Wariancja skumulowana (%)"],
        [
            ["PC1", "2.3543", "29.43%", "29.43%"],
            ["PC2", "1.5029", "18.79%", "48.22%"],
            ["PC3", "1.1078", "13.85%", "62.06%"],
            ["PC4", "0.8677", "10.85%", "72.91%"],
            ["PC5", "0.7784", "9.73%", "82.64%"],
            ["PC6", "0.5370", "6.71%", "89.35%"],
            ["PC7", "0.4628", "5.78%", "95.14%"],
            ["PC8", "0.3891", "4.86%", "100.00%"],
        ],
    )

    add_figure(
        doc,
        RESULTS_DIR / "pca_variance.png",
        "Rys. 1. Udział wyjaśnianej wariancji przez kolejne główne składowe (własne PCA).",
        width_in=5.4,
    )

    doc.add_paragraph(
        "Analiza ładunków (współczynników wektorów własnych) pokazuje sensowną interpretację fizjologiczną: "
        "PC1 reprezentuje ogólny profil ryzyka metabolicznego (dodatnie wagi dla glukozy 0.434, grubości fałdu 0.401, "
        "BMI 0.388, wieku 0.371, insuliny 0.362 i ciśnienia 0.351). PC2 kontrastuje wiek (-0.520) i liczbę ciąż (-0.561) "
        "z BMI (0.380) i wskaźnikiem dziedziczności (0.317)."
    )

    add_figure(
        doc,
        RESULTS_DIR / "pca_2d_projection.png",
        "Rys. 2. Projekcja zbioru uczącego na dwie pierwsze składowe (PC1, PC2). Widoczne silne nakładanie się klas w 2D.",
        width_in=5.3,
    )

    doc.add_paragraph(
        "Jak wynika z rysunku 2, klasy nie są liniowo separowalne w przestrzeni 2D (pierwsze 2 składowe wyjaśniają "
        "zaledwie 48.22% wariancji). Przeprowadzono eksperyment porównujący jakość klasyfikacji sieci MLP (16, 8) "
        "w zależności od liczby zachowanych składowych k (przy balansowaniu oversample):"
    )

    add_styled_table(
        doc,
        ["Liczba składowych (k)", "Wyjaśniona wariancja (%)", "Accuracy", "Recall", "F1-score", "ROC-AUC"],
        [
            ["2", "48.22%", "0.6169", "0.9259", "0.6289", "0.7730"],
            ["3", "62.06%", "0.7013", "0.7222", "0.6290", "0.7406"],
            ["4", "72.91%", "0.6623", "0.7037", "0.5938", "0.7604"],
            ["5 (wybrane)", "82.64%", "0.6883", "0.7222", "0.6190", "0.7639"],
            ["6", "89.35%", "0.6818", "0.7593", "0.6260", "0.7772"],
            ["7", "95.14%", "0.7013", "0.7037", "0.6230", "0.7802"],
            ["8 (bez redukcji)", "100.00%", "0.7013", "0.7963", "0.6515", "0.8093"],
        ],
    )

    doc.add_paragraph(
        "Świadoma decyzja dotycząca redukcji: Wybrano k = 5 składowych (redukcja wymiarowości o 37.5%, zachowane 82.64% "
        "wariancji). Przy k = 2–3 dochodzi do zbyt dużej utraty informacji, natomiast dla k = 5 lub k = 6 (89.35%) "
        "model zachowuje stabilną jakość przy mniejszej liczbie wag w sieci neuronowej. Warto jednocześnie uczciwie "
        "zauważyć, że przy zaledwie 8 cechach wejściowych PCA nie jest niezbędne do przyspieszenia obliczeń — pełne 8 "
        "składowych daje najwyższy ROC-AUC (0.8093), ponieważ nawet drobne składowe (PC6–PC8) niosą użyteczny sygnał "
        "diagnostyczny."
    )

    # 5. Balansowanie klas
    doc.add_heading("5. Balansowanie klas — dlaczego, jaka technika i czy ma sens", level=1)
    doc.add_paragraph(
        "W zbiorze Pima Indians Diabetes klasa pozytywna (cukrzyca) stanowi 34.9% próbek. Bez balansowania sieć "
        "neuronowa minimalizując funkcję straty osiąga pozornie akceptowalną dokładność (Accuracy), ale w praktyce "
        "często przewiduje klasę większościową (zdrową). W medycynie najważniejszą metryką jest czułość (Recall) — "
        "odsetek poprawnie wykrytych osób chorych."
    )
    doc.add_paragraph(
        "Przetestowano 4 strategie balansowania, pamiętając o kluczowej zasadzie: balansujemy WYŁĄCZNIE zbiór uczący, "
        "natomiast zbiór testowy pozostawiamy w oryginalnym rozkładzie."
    )

    add_styled_table(
        doc,
        ["Technika", "Próbki uczące", "Accuracy", "Precision", "Recall (czułość)", "F1-score", "ROC-AUC"],
        [
            ["none (brak)", "614", "0.6558", "0.5172", "0.2778", "0.3614", "0.7163"],
            ["oversample (wybrane)", "800", "0.6883", "0.5417", "0.7222", "0.6190", "0.7639"],
            ["undersample", "428", "0.6818", "0.5342", "0.7222", "0.6142", "0.7509"],
            ["smote_like", "800", "0.6688", "0.5176", "0.8148", "0.6331", "0.7343"],
        ],
    )

    doc.add_paragraph(
        "Wnioski z balansowania: Balansowanie ma w tym zadaniu ogromny sens. Brak balansowania skutkuje katastrofalnie "
        "niską czułością (Recall = 0.2778 — model przeocza ponad 72% chorych!). Zastosowanie Random Oversampling "
        "(powielenie klasy mniejszościowej do równowagi 400:400) podnosi Recall z 0.2778 do 0.7222, F1 z 0.3614 do "
        "0.6190 oraz ROC-AUC z 0.7163 do 0.7639. Technika SMOTE osiąga jeszcze wyższy Recall (0.8148) i F1 (0.6331). "
        "Undersampling również poprawia czułość, ale zmniejsza zbiór uczący do 428 próbek, co przy sieciach neuronowych "
        "jest mniej korzystne niż oversampling."
    )

    # 6. Dobór sieci neuronowej
    doc.add_heading("6. Architektura sieci neuronowej — typ, warstwy i liczba neuronów", level=1)
    doc.add_paragraph(
        "Do klasyfikacji wybrano wielowarstwowy perceptron (MLP — Multi-Layer Perceptron) z następującą konfiguracją:"
    )
    add_bullet(doc, "Funkcja aktywacji: ", "ReLU w warstwach ukrytych (zapobiega zanikaniu gradientu i dobrze modeluje nieliniowe zależności), funkcja logistyczna (sigmoid) na wyjściu.")
    add_bullet(doc, "Optymalizator: ", "Adam (learning_rate_init = 0.001) z adaptacyjnym krokiem uczenia.")
    add_bullet(doc, "Ochrona przed przeuczeniem: ", "Regularyzacja L2 (alpha = 0.01) oraz wczesne zatrzymanie (early_stopping = True na 15% walidacji, n_iter_no_change = 25), co jest kluczowe przy niewielkim zbiorze danych.")

    add_styled_table(
        doc,
        ["Warstwy ukryte", "Liczba epok", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"],
        [
            ["(8,)", "115", "0.6429", "0.4930", "0.6481", "0.5600", "0.7220"],
            ["(16,)", "49", "0.6623", "0.5132", "0.7222", "0.6000", "0.7439"],
            ["(16, 8) (domyślna)", "105", "0.6883", "0.5417", "0.7222", "0.6190", "0.7639"],
            ["(32, 16)", "67", "0.6948", "0.5507", "0.7037", "0.6179", "0.7674"],
            ["(64, 32, 16)", "61", "0.7143", "0.5676", "0.7778", "0.6562", "0.7815"],
        ],
    )

    doc.add_paragraph(
        "Analiza architektur: Pojedyncza mała warstwa (8,) ma zbyt małą pojemność, aby dobrze rozdzielić klasy po PCA. "
        "Przejście na dwie warstwy ukryte (16, 8) lub (32, 16) wyraźnie poprawia F1 (ok. 0.62) i ROC-AUC (ok. 0.76–0.77). "
        "Najlepsze wyniki w tym eksperymencie uzyskała sieć 3-warstwowa (64, 32, 16) z regularyzacją L2 i wczesnym "
        "zatrzymaniem (Accuracy = 0.7143, Recall = 0.7778, F1 = 0.6562, ROC-AUC = 0.7815), przy czym mniejsza sieć "
        "(16, 8) pozostaje bezpiecznym, lekkim punktem odniesienia o niskim ryzyku przeuczenia."
    )

    add_figure(
        doc,
        RESULTS_DIR / "nn_loss_curve.png",
        "Rys. 3. Krzywa funkcji straty (Cross-Entropy Loss) podczas uczenia sieci MLP (16, 8) na danych po PCA.",
        width_in=5.3,
    )

    # 7. Wynik końcowy i wnioski
    doc.add_heading("7. Wynik końcowy, stopień wyuczenia modelu i wnioski", level=1)
    doc.add_paragraph(
        "Dla konfiguracji bazowej (CustomPCA k=5, standaryzacja Z-score, imputacja zer medianą, oversample, "
        "MLP (16, 8)) uzyskano następujące wyniki na ciągu uczącym oraz niezależnym ciągu testującym:"
    )
    add_styled_table(
        doc,
        ["Zbiór / Metryka", "Wynik (%)", "Szczegóły"],
        [
            ["Train Accuracy (zbalansowany)", "77.12%", "Zbiór uczący po oversamplingu (800 próbek)"],
            ["Train Accuracy (oryginalny)", "76.38%", "Oryginalny zbiór uczący (614 próbek)"],
            ["Test Accuracy (ogólna trafność)", "68.83%", "106 / 154 poprawnie sklasyfikowanych pacjentek"],
            ["Różnica Train (oryg.) - Test", "7.55 p.p.", "Umiarkowana różnica — brak silnego przeuczenia"],
            ["Recall (czułość — chorzy)", "72.22%", "39 / 54 wykrytych przypadków cukrzycy"],
            ["Specificity (swoistość — zdrowi)", "67.00%", "67 / 100 poprawnie rozpoznanych osób zdrowych"],
            ["Precision (precyzja)", "54.17%", "39 / 72 trafnych alarmów pozytywnych"],
            ["F1-score", "61.90%", "Średnia harmoniczna Precision i Recall"],
            ["ROC-AUC", "76.39%", "Zdolność separacji klas niezależna od progu"],
        ],
    )
    add_styled_table(
        doc,
        ["Rzeczywista \\ Predykcja", "Przewidziana: Zdrowa (0)", "Przewidziana: Cukrzyca (1)"],
        [
            ["Rzeczywista: Zdrowa (0)", "67 (TN)", "33 (FP — fałszywy alarm)"],
            ["Rzeczywista: Cukrzyca (1)", "15 (FN — przeoczona)", "39 (TP — wykryta)"],
        ],
    )
    doc.add_paragraph(
        "Porównanie z wariantem rozszerzonym: Przy zachowaniu tej samej redukcji PCA (k=5) oraz balansowania "
        "oversample większa sieć (64, 32, 16) osiągnęła na teście 71.43% Accuracy, 77.78% Recall i 78.15% ROC-AUC. "
        "Z kolei rezygnacja z redukcji wymiaru (k=8, 100% wariancji) dla sieci (16, 8) podnosi wynik ROC-AUC do 80.93% "
        "(Recall = 79.63%, Accuracy = 70.13%)."
    )

    doc.add_paragraph("Podsumowanie i możliwości dalszego rozwoju:")
    add_bullet(doc, "Poprawność metodologiczna: ", "Własna implementacja PCA działa poprawnie i bez wycieku danych między zbiorem uczącym a testującym.")
    add_bullet(doc, "Rola preprocessingu: ", "Imputacja zer oraz standaryzacja Z-score są w tym zbiorze ważniejsze dla jakości modelu niż sama redukcja wymiaru.")
    add_bullet(doc, "Ograniczenia: ", "Ponad połowa wartości insuliny (374/768) to braki danych, co ogranicza maksymalną osiągalną precyzję. Dalszą poprawę można uzyskać przez walidację krzyżową (k-fold CV) oraz dostrojenie progu decyzyjnego prawdopodobieństwa pod kątem wyższego Recall.")

    # 8. Organizacja kodu
    doc.add_heading("8. Organizacja kodu źródłowego", level=1)
    add_styled_table(
        doc,
        ["Plik", "Rola w projekcie"],
        [
            ["config.py", "Parametry eksperymentu (ścieżki, podział, imputacja, balansowanie, k w PCA, MLP)"],
            ["pca_custom.py", "Własna implementacja algorytmu PCA (CustomPCA) oparta na NumPy"],
            ["data_preprocessing.py", "Wczytanie ARFF, podział stratyfikowany, imputacja zer, oversample / undersample / SMOTE"],
            ["neural_network.py", "Trening MLPClassifier, obliczanie metryk i porównanie architektur"],
            ["main.py", "Skrypt uruchomieniowy generujący tabele wyników i wykresy w results/"],
        ],
    )

    doc.save(OUTPUT_DOCX)
    print(f"Zapisano sprawozdanie: {OUTPUT_DOCX}")


if __name__ == "__main__":
    build_report()
