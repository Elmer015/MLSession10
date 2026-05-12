from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from teen_mental_health_utils import (
    MODEL_PATH,
    TARGET_COLUMN,
    build_model_pipeline,
    load_teen_mental_health_data,
    select_features,
)


def main():
    dataframe = load_teen_mental_health_data()
    features = select_features(dataframe)
    target = dataframe[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    pipeline = build_model_pipeline()
    pipeline.fit(x_train, y_train)

    predictions = pipeline.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"Training rows: {len(x_train)}")
    print(f"Validation rows: {len(x_test)}")
    print(f"Validation accuracy: {accuracy:.4f}")
    print(classification_report(y_test, predictions))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(pipeline, MODEL_PATH, protocol=4)
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
