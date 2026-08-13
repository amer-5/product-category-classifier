import re

import pandas as pd

TITLE_COL = "Product Title"

NUMERIC_FEATURE_COLUMNS = [
    "title_word_count",
    "title_char_count",
    "title_digit_count",
    "title_has_digit",
    "title_acronym_count",
    "title_longest_word_len",
]

CATEGORY_CANONICAL_MAP = {
    "fridge freezers": "Fridge Freezers",
    "washing machines": "Washing Machines",
    "mobile phones": "Mobile Phones",
    "mobile phone": "Mobile Phones",
    "cpus": "CPUs",
    "cpu": "CPUs",
    "tvs": "TVs",
    "fridges": "Fridges",
    "fridge": "Fridges",
    "dishwashers": "Dishwashers",
    "digital cameras": "Digital Cameras",
    "microwaves": "Microwaves",
    "freezers": "Freezers",
}


def standardize_category(series):
    return series.str.strip().str.lower().map(CATEGORY_CANONICAL_MAP)


def _acronym_count(title):
    words = str(title).split()
    return sum(1 for w in words if len(w) > 1 and w.isupper())


def _longest_word_len(title):
    words = str(title).split()
    return max((len(w) for w in words), default=0)


def add_title_features(df, title_col=TITLE_COL):
    df = df.copy()
    titles = df[title_col].astype(str)

    df["title_clean"] = titles.str.lower().str.strip()
    df["title_word_count"] = titles.str.split().apply(len)
    df["title_char_count"] = titles.str.len()
    df["title_digit_count"] = titles.apply(lambda t: len(re.findall(r"\d", t)))
    df["title_has_digit"] = (df["title_digit_count"] > 0).astype(int)
    df["title_acronym_count"] = titles.apply(_acronym_count)
    df["title_longest_word_len"] = titles.apply(_longest_word_len)

    return df


def load_clean_products(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    df = df.dropna(subset=["Product Title", "Category Label"]).copy()
    df["Category Label"] = standardize_category(df["Category Label"])
    df = df.dropna(subset=["Category Label"])

    df = add_title_features(df)
    return df


def build_feature_frame(titles):
    frame = pd.DataFrame({TITLE_COL: titles})
    return add_title_features(frame)
