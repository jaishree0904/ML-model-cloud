import pandas as pd
from sklearn.model_selection import train_test_split
import joblib

# Import from ml folder
from ml.data import process_data
from ml.model import train_model, compute_model_metrics, inference


def main():
    # ✅ Load cleaned data
    data = pd.read_csv("data/census_clean.csv")
    data.columns = data.columns.str.strip()
    print(f"✅ Loaded data: {data.shape[0]} rows, {data.shape[1]} columns")

    # Split data
    train, test = train_test_split(data, test_size=0.20, random_state=42)

    # Define categorical features
    cat_features = [
        "workclass",
        "education",
        "marital-status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "native-country",
    ]

    # Process data
    X_train, y_train, encoder, lb = process_data(
        train, categorical_features=cat_features, label="salary", training=True
    )
    X_test, y_test, _, _ = process_data(
        test, categorical_features=cat_features, label="salary", training=False, encoder=encoder, lb=lb
    )

    print("✅ Data processed successfully.")

    # Train model
    model = train_model(X_train, y_train)
    print("✅ Model trained successfully.")

    # Evaluate model
    preds = inference(model, X_test)
    precision, recall, fbeta = compute_model_metrics(y_test, preds)

    print(f"\n📊 Model Performance:")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1 (FBeta): {fbeta:.3f}\n")

    # Save model and encoders
    joblib.dump(model, "model/trained_model.pkl")
    joblib.dump(encoder, "model/encoder.pkl")
    joblib.dump(lb, "model/lb.pkl")

    print("✅ Model and encoders saved to 'model/' folder.")


if __name__ == "__main__":
    main()
