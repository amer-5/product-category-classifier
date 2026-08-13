# Predikcija kategorije proizvoda na osnovu naslova

Model mašinskog učenja koji na osnovu naziva proizvoda (npr. `bosch wap28390gb 8kg 1400 spin`)
automatski predviđa njegovu kategoriju (npr. `Washing Machines`). Cilj je da se ubrza i
automatizuje unos novih proizvoda na online prodajnoj platformi.

## Struktura projekta

```
.
├── products.csv                             # skup podataka (35.000+ proizvoda)
├── features.py                              # zajednička priprema podataka i inženjering karakteristika
├── train_model.py                           # trenira i poredi modele, čuva finalni model
├── predict_category.py                      # interaktivno testiranje modela iz konzole
├── product_category_classification.ipynb    # kompletna analiza, EDA, treniranje i evaluacija
├── model/
│   └── product_category_model.pkl           # sačuvan (istreniran) finalni model
├── requirements.txt
└── README.md
```

## Podaci

`products.csv` sadrži kolone: `product ID`, `Product Title`, `Merchant ID`,
`Category Label`, `Product Code`, `Number of Views`, `Merchant Rating`, `Listing Date`.

Za predikciju kategorije koristimo samo `Product Title`. Podaci nisu savršeni:
- neki redovi nemaju naslov ili kategoriju (uklonjeni);
- kolona `Category Label` sadrži duplirane kategorije zapisane na različite načine
  (npr. `fridge` i `Fridges`, `CPU` i `CPUs`, `Mobile Phone` i `Mobile Phones`) -
  standardizovane na jedinstven naziv u `features.py` (`CATEGORY_CANONICAL_MAP`).

Nakon čišćenja: ~34.500 proizvoda u 10 kategorija.

## Inženjering karakteristika

Pored TF-IDF reprezentacije teksta naslova, dodate su numeričke karakteristike izvedene iz
naslova (`features.py`):

| Karakteristika | Opis |
|---|---|
| `title_word_count` | broj reči u naslovu |
| `title_char_count` | broj karaktera u naslovu |
| `title_digit_count` | broj cifara u naslovu (kapaciteti, modeli) |
| `title_has_digit` | da li naslov uopšte sadrži cifru |
| `title_acronym_count` | broj reči napisanih velikim slovima (npr. `LED`, `USB`) |
| `title_longest_word_len` | dužina najduže reči (npr. dugačke šifre modela) |

## Model

`TfidfVectorizer` (uni + bigrami, do 8000 reči) nad naslovom + numeričke karakteristike
(skalirane `StandardScaler`-om) kombinovane su kroz `ColumnTransformer`, a ceo preprocessing
i klasifikator čine jedan `sklearn Pipeline` - zato se ceo tok (od sirovog naslova do
predikcije) čuva kao jedan `.pkl` fajl.

Upoređena su tri modela (80/20 stratifikovana podela, `random_state=42`):

| Model | Accuracy | Weighted F1 |
|---|---|---|
| **Linear SVC** | **0.961** | **0.961** |
| Random Forest | 0.961 | 0.961 |
| Logistic Regression | 0.957 | 0.957 |

Izabran je **Linear SVC** (najbolji weighted F1), a finalni model je zatim ponovo istreniran
nad **celim** očišćenim skupom podataka (train + test) radi maksimalnog iskorišćenja
podataka za produkciju - detalji i obrazloženje u svesci, sekcija 9.

Najčešća greška modela (kod sva tri kandidata) je zamena kategorija `Fridges` i
`Fridge Freezers` - suštinski slični proizvodi sa preklapajućim rečnikom u naslovu. Ovo je
dobra polazna tačka za dalje unapređenje (videti zaključak u svesci).

## Pokretanje

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Treniranje modela

```bash
python3 train_model.py
```

Skripta učitava i čisti `products.csv`, poredi tri modela, ispisuje metrike za svaki i čuva
najbolji (ponovo treniran nad celim skupom) u `model/product_category_model.pkl`.

### Interaktivna predikcija

```bash
python3 predict_category.py
```

```
Unesi naziv proizvoda za predikciju kategorije (ili 'exit' za izlaz):
> bosch wap28390gb 8kg 1400 spin
Predvidjena kategorija: Washing Machines
> exit
```

### Sveska sa analizom

Otvori `product_category_classification.ipynb` (Jupyter/Colab) da vidiš kompletan proces:
istraživanje i čišćenje podataka, inženjering karakteristika, treniranje i poređenje modela,
matrice zabune i zaključak.

## Šta bih dalje uradio

- dodatna karakteristika koja eksplicitno prepoznaje ključne reči vezane za kategorije koje
  se najčešće mešaju (npr. "freezer", "combi");
- cross-validacija umesto jedne podele radi pouzdanije procene;
- podešavanje hiperparametara (`C` kod Logistic Regression/Linear SVC,
  `max_depth`/`n_estimators` kod Random Forest-a);
- character-level TF-IDF za bolje hvatanje šifri modela pisanih bez razmaka
  (npr. `kgv39vl31g`).
