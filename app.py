from flask import Flask, render_template, request
import joblib
import numpy as np
import os
from ml_engine import AQIEngine
app = Flask(__name__)

# Ensure models exist
if not os.path.exists('models/lr_model.pkl'):
    engine = AQIEngine()
    engine.train_models()

# Load Models
lr_model = joblib.load('models/lr_model.pkl')
kmeans_model = joblib.load('models/kmeans_model.pkl')
scaler = joblib.load('models/scaler.pkl')

def get_cluster_info(cluster_id):
    info = {
        0: ("Moderate", "orange"),
        1: ("Poor/Hazardous", "red"),
        2: ("Good", "green")
    }
    return info.get(cluster_id, ("Unknown", "grey"))

@app.route('/')
def home():
    return render_template('index.html', result=None)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Extract features from form
        features = [float(request.form[x]) for x in ['pm25', 'pm10', 'no2', 'so2', 'co', 'o3']]
        
        # Transform and Predict
        features_scaled = scaler.transform([features])
        predicted_aqi = lr_model.predict(features_scaled)[0]
        cluster_id = kmeans_model.predict(features_scaled)[0]
        
        category, color = get_cluster_info(cluster_id)

        result = {
            "aqi": round(predicted_aqi, 2),
            "category": category,
            "color": color,
            "inputs": request.form
        }
        return render_template('index.html', result=result)
    except Exception as e:
        return render_template('index.html', error=str(e))

if __name__ == '__main__':
    app.run(debug=True)