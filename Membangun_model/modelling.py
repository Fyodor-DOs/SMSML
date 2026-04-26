"""
Modelling - Titanic Survival Prediction (Kriteria 2).
Model: RandomForestClassifier + MLflow autolog
"""
import os, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import mlflow, mlflow.sklearn

def main():
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "titanic_preprocessing", "titanic_preprocessed.csv")
    df = pd.read_csv(data_path)
    print(f"Dataset loaded: {df.shape}")
    X = df.drop(columns=['survived'])
    y = df['survived']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    mlflow.set_experiment("Titanic_Survival")
    mlflow.sklearn.autolog()
    with mlflow.start_run(run_name="RandomForest_Titanic"):
        model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Classification Report:\n{classification_report(y_test, y_pred)}")

if __name__ == "__main__":
    main()
