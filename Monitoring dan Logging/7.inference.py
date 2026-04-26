"""
Inference test - Titanic Prediction API (Kriteria 4).
Features: pclass, sex(0=female,1=male), age, sibsp, parch, fare, embarked(0=C,1=Q,2=S)
"""
import requests, time, sys

API_URL = "http://localhost:8000"
SAMPLES = [
    {"name": "Rich Woman 1st",    "features": [1, 0, 29, 0, 0, 211.3, 2]},
    {"name": "Poor Man 3rd",      "features": [3, 1, 25, 0, 0, 7.25, 2]},
    {"name": "Child 2nd Class",   "features": [2, 1, 5, 1, 2, 26.0, 2]},
    {"name": "Old Man 1st",       "features": [1, 1, 60, 1, 0, 75.0, 0]},
    {"name": "Young Woman 3rd",   "features": [3, 0, 22, 0, 0, 7.75, 1]},
    {"name": "Family Man 2nd",    "features": [2, 1, 35, 1, 3, 40.0, 2]},
    {"name": "Solo Woman 1st",    "features": [1, 0, 40, 0, 0, 100.0, 0]},
    {"name": "Teen Boy 3rd",      "features": [3, 1, 16, 3, 1, 20.0, 2]},
    {"name": "Middle Age 2nd",    "features": [2, 0, 45, 1, 0, 30.0, 2]},
    {"name": "Crew Man 3rd",      "features": [3, 1, 30, 0, 0, 8.05, 2]},
]

def main():
    print("=" * 60)
    print("Inference Test - Titanic Prediction API")
    print("=" * 60)
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        print(f"\nHealth Check: {r.json()}\n")
    except:
        print(f"\n[ERROR] API tidak berjalan! Jalankan: python 3.prometheus_exporter.py")
        sys.exit(1)
    print(f"{'No':<5}{'Sample':<22}{'Pred':<7}{'Class':<18}{'Latency':<10}")
    print("-" * 60)
    for i, s in enumerate(SAMPLES, 1):
        t = time.time()
        r = requests.post(f"{API_URL}/predict", json={"features": s["features"]})
        lat = time.time() - t
        res = r.json()
        print(f"{i:<5}{s['name']:<22}{res['prediction']:<7}{res['class_name']:<18}{lat:.4f}s")
        time.sleep(2)
    print(f"\n{'='*60}")
    print(f"[OK] Selesai! Cek Prometheus di http://localhost:9090")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
