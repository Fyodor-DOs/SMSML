"""
Prometheus Exporter + Flask API - Titanic Survival Prediction (Kriteria 4).
Metrics: prediction_request_count, prediction_request_latency_seconds, prediction_class_count
"""
import time, numpy as np
from flask import Flask, request, jsonify
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

REQUEST_COUNT = Counter('prediction_request_count', 'Total prediction requests', ['method', 'endpoint', 'status'])
REQUEST_LATENCY = Histogram('prediction_request_latency_seconds', 'Prediction request latency', ['endpoint'], buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5])
PREDICTION_CLASS_COUNT = Counter('prediction_class_count', 'Prediction count per class', ['predicted_class'])

CLASSES = {0: 'not_survived', 1: 'survived'}
app = Flask(__name__)
model = None
feat_scaler = None

def load_model():
    global model, feat_scaler
    import seaborn as sns, pandas as pd
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    df = sns.load_dataset('titanic')
    df = df[['survived','pclass','sex','age','sibsp','parch','fare','embarked']].copy()
    df['age'] = df['age'].fillna(df['age'].median())
    df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])
    df['sex'] = LabelEncoder().fit_transform(df['sex'])
    df['embarked'] = LabelEncoder().fit_transform(df['embarked'])
    X = df.drop(columns=['survived'])
    y = df['survived']
    feat_scaler = StandardScaler()
    num_cols = [0, 2, 3, 4, 5]  # pclass idx=0, age=2, sibsp=3, parch=4, fare=5
    X_scaled = X.copy()
    X_scaled.iloc[:, num_cols] = feat_scaler.fit_transform(X.iloc[:, num_cols])
    X_train, _, y_train, _ = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    print("[OK] Titanic model trained successfully")

@app.route('/')
def index():
    return jsonify({"service": "Titanic Prediction API", "endpoints": {"/health": "GET", "/predict": "POST", "/metrics": "GET"}})

@app.route('/health')
def health():
    return jsonify({"status": "healthy", "model_loaded": model is not None})

@app.route('/predict', methods=['POST'])
def predict():
    start_time = time.time()
    try:
        data = request.get_json()
        features = np.array(data['features']).reshape(1, -1)
        prediction = int(model.predict(features)[0])
        latency = time.time() - start_time
        REQUEST_COUNT.labels(method='POST', endpoint='/predict', status='200').inc()
        REQUEST_LATENCY.labels(endpoint='/predict').observe(latency)
        PREDICTION_CLASS_COUNT.labels(predicted_class=CLASSES[prediction]).inc()
        return jsonify({"prediction": prediction, "class_name": CLASSES[prediction], "latency": round(latency, 4)})
    except Exception as e:
        REQUEST_COUNT.labels(method='POST', endpoint='/predict', status='500').inc()
        return jsonify({"error": str(e)}), 500

@app.route('/metrics')
def metrics():
    return generate_latest(), 200, {'Content-Type': CONTENT_TYPE_LATEST}

if __name__ == '__main__':
    print("=" * 50)
    print("Titanic Prediction API + Prometheus Exporter")
    print("=" * 50)
    load_model()
    print("Server running at http://localhost:8000")
    print("Metrics at http://localhost:8000/metrics")
    print("=" * 50)
    app.run(host='0.0.0.0', port=8000)
