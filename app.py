from flask import Flask, request, jsonify, send_from_directory
import numpy as np
import pandas as pd
import joblib
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

app = Flask(__name__, static_folder='.')

# Global models
rf = None
ridge = None
nn = None
scaler = None

MODEL_FILES = ["rf.pkl", "ridge.pkl", "nn.pkl", "scaler.pkl"]

# ---------------- HOME ----------------
@app.route('/')
def home():
    return send_from_directory('.', 'index.html')


# ---------------- STATUS ----------------
@app.route('/status')
def status():
    if all(os.path.exists(f) for f in MODEL_FILES):
        return jsonify({"status": "Model ready"})
    return jsonify({"status": "Model not trained"})


# ---------------- TRAIN MODEL ----------------
@app.route('/train', methods=['POST'])
def train():

    global rf, ridge, nn, scaler

    try:
        # You can replace with real dataset later
        data = pd.DataFrame({
            'rainfall': np.random.randint(50, 300, 300),
            'temp': np.random.randint(15, 40, 300),
            'humidity': np.random.randint(30, 90, 300),
            'irrigation': np.random.randint(10, 100, 300),
            'soil': np.random.randint(1, 3, 300),
            'crop': np.random.randint(1, 3, 300),
            'yield': np.random.randint(20, 150, 300)
        })

        X = data.drop('yield', axis=1)
        y = data['yield']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

        # Models
        rf = RandomForestRegressor()
        ridge = Ridge()
        nn = MLPRegressor(max_iter=500)

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)

        # Train
        rf.fit(X_train, y_train)
        ridge.fit(X_train_scaled, y_train)
        nn.fit(X_train_scaled, y_train)

        # Save models
        joblib.dump(rf, "rf.pkl")
        joblib.dump(ridge, "ridge.pkl")
        joblib.dump(nn, "nn.pkl")
        joblib.dump(scaler, "scaler.pkl")

        return jsonify({"message": "Model trained successfully!"})

    except Exception as e:
        return jsonify({"error": str(e)})


# ---------------- LOAD MODEL ----------------
def load_models():
    global rf, ridge, nn, scaler

    if all(os.path.exists(f) for f in MODEL_FILES):
        rf = joblib.load("rf.pkl")
        ridge = joblib.load("ridge.pkl")
        nn = joblib.load("nn.pkl")
        scaler = joblib.load("scaler.pkl")


# ---------------- PREDICT ----------------
@app.route('/predict', methods=['POST'])
def predict():

    global rf, ridge, nn, scaler

    if rf is None:
        load_models()

    if rf is None:
        return jsonify({"error": "Model not trained yet. Call /train first."})

    try:
        data = request.json

        input_data = np.array([[
            data['rainfall'],
            data['temp'],
            data['humidity'],
            data['irrigation'],
            data['soil'],
            data['crop']
        ]])

        # Predictions
        rf_pred = rf.predict(input_data)[0]

        scaled = scaler.transform(input_data)
        ridge_pred = ridge.predict(scaled)[0]
        nn_pred = nn.predict(scaled)[0]

        # Hybrid model
        final = 0.4 * rf_pred + 0.3 * ridge_pred + 0.3 * nn_pred

        # Recommendation
        if final < 50:
            rec = "Improve irrigation and soil nutrients"
        elif final < 100:
            rec = "Optimize water usage and monitor weather"
        else:
            rec = "High yield - maintain practices"

        return jsonify({
            "yield": round(final, 2),
            "recommendation": rec,
            "rf": round(rf_pred, 2),
            "ridge": round(ridge_pred, 2),
            "nn": round(nn_pred, 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)})


# ---------------- RUN ----------------
if __name__ == '__main__':
    load_models()
    app.run(debug=True)
