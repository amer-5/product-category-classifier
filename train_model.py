import pickle

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from features import NUMERIC_FEATURE_COLUMNS, load_clean_products

DATA_PATH = "products.csv"
MODEL_PATH = "model/product_category_model.pkl"


def build_pipeline(classifier):
    preprocessor = ColumnTransformer(
        transformers=[
            ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1, 2)), "title_clean"),
            ("numeric", StandardScaler(), NUMERIC_FEATURE_COLUMNS),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])


def main():
    df = load_clean_products(DATA_PATH)

    X = df[["title_clean"] + NUMERIC_FEATURE_COLUMNS]
    y = df["Category Label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Linear SVC": LinearSVC(),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    best_name, best_pipeline, best_f1 = None, None, -1.0

    for name, clf in candidates.items():
        pipeline = build_pipeline(clf)
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")

        print(f"=== {name} ===")
        print(f"Accuracy: {acc:.4f}  Weighted F1: {f1:.4f}")
        print(classification_report(y_test, y_pred))

        if f1 > best_f1:
            best_name, best_pipeline, best_f1 = name, pipeline, f1

    print(f"Najbolji model: {best_name} (weighted F1 = {best_f1:.4f})")

    final_pipeline = build_pipeline(candidates[best_name])
    final_pipeline.fit(X, y)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(final_pipeline, f)

    print(f"Model sacuvan u {MODEL_PATH}")


if __name__ == "__main__":
    main()
