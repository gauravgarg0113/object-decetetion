import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from clean_dataset import load_and_clean_csv

def train_model():
    df = load_and_clean_csv("data.csv")

    X = df[["height", "temp"]]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    model = RandomForestClassifier(n_estimators=300, random_state=42)
    model.fit(X_train, y_train)

    acc = model.score(X_test, y_test)

    print(f"\nModel trained! Accuracy: {acc * 100:.2f}%")

    joblib.dump(model, "model.pkl")
    print("Model saved to model.pkl")

if __name__ == "__main__":
    train_model()
