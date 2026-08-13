import pickle

from features import NUMERIC_FEATURE_COLUMNS, build_feature_frame

MODEL_PATH = "model/product_category_model.pkl"


def load_model(path=MODEL_PATH):
    with open(path, "rb") as f:
        return pickle.load(f)


def predict_title(model, title):
    frame = build_feature_frame([title])
    X = frame[["title_clean"] + NUMERIC_FEATURE_COLUMNS]
    return model.predict(X)[0]


def main():
    model = load_model()
    print("Unesi naziv proizvoda za predikciju kategorije (ili 'exit' za izlaz):")
    while True:
        title = input("> ").strip()
        if title.lower() == "exit":
            break
        if not title:
            continue
        category = predict_title(model, title)
        print(f"Predvidjena kategorija: {category}")


if __name__ == "__main__":
    main()
