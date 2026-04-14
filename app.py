"""
TerraX — AI Crop Recommendation System
Flask Backend  |  ML-Only Version (No Gemini Required)
"""
import os, re, pickle
from flask import Flask, request, jsonify, render_template, send_from_directory
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

# ── load ML model if trained ────────────────────────────
ML_MODEL = None
MODEL_PATH = os.path.join(os.path.dirname(__file__), "crop_model.pkl")
if os.path.exists(MODEL_PATH):
    try:
        with open(MODEL_PATH, "rb") as f:
            ML_MODEL = pickle.load(f)
        print("✅  ML model loaded")
    except Exception as e:
        print(f"⚠️  ML model load failed: {e}")
else:
    print("ℹ️  No crop_model.pkl — run  python train_model.py  once after downloading Kaggle CSV")


@app.route("/")
def index():
    return render_template("index.html")

@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory('static', filename)


@app.route("/predict", methods=["POST"])
def predict():
    """Quick ML prediction for map view - returns just the crop name"""
    data = request.get_json(force=True)
    
    N           = float(data.get("N", 90))
    P           = float(data.get("P", 42))
    K           = float(data.get("K", 43))
    temperature = float(data.get("temperature", 24))
    humidity    = float(data.get("humidity", 82))
    ph          = float(data.get("ph", 6.5))
    rainfall    = float(data.get("rainfall", 202))
    
    if ML_MODEL is None:
        return jsonify({"success": False, "error": "ML model not loaded"}), 500
    
    try:
        import numpy as np
        prediction = ML_MODEL.predict(np.array([[N,P,K,temperature,humidity,ph,rainfall]]))[0]
        return jsonify({"success": True, "crop": prediction})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# Crop information database (based on Kaggle dataset crops)
CROP_INFO = {
    "rice": {
        "rotation": "Rice → Wheat/Mustard → Moong (Green Gram)",
        "climate": "Requires high humidity (80-90%), high rainfall (200+ mm), warm temperatures (20-35°C). Ensure proper water management.",
        "profit": "₹25,000-40,000 per acre depending on MSP and yield."
    },
    "wheat": {
        "rotation": "Wheat → Rice → Moong/Green Gram",
        "climate": "Cool season crop. Needs moderate humidity (50-70%), less rainfall (75-150 mm), temperatures 15-25°C.",
        "profit": "₹22,000-35,000 per acre. MSP support available."
    },
    "maize": {
        "rotation": "Maize → Wheat → Moong or Maize → Potato → Wheat",
        "climate": "Warm season crop. Needs moderate rainfall (100-150 mm), temperatures 18-27°C, well-drained soil.",
        "profit": "₹20,000-32,000 per acre. Good for fodder and grain both."
    },
    "chickpea": {
        "rotation": "Chickpea → Rice → Moong or Chickpea → Wheat → Fallow",
        "climate": "Rabi season crop. Needs low rainfall (60-100 mm), cool temperatures (15-25°C), moderate humidity.",
        "profit": "₹30,000-50,000 per acre. High protein content, good market price."
    },
    "kidneybeans": {
        "rotation": "Kidney Beans → Wheat → Moong or Kidney Beans → Rice → Fallow",
        "climate": "Warm season. Needs moderate rainfall (90-120 mm), temperatures 20-30°C, well-drained soil.",
        "profit": "₹28,000-45,000 per acre. Good export potential."
    },
    "pigeonpeas": {
        "rotation": "Pigeon Pea → Wheat → Moong or Pigeon Pea → Rice → Fallow",
        "climate": "Deep root system, drought tolerant. Needs 60-100 mm rainfall, warm temperatures 20-35°C.",
        "profit": "₹25,000-40,000 per acre. Fixes nitrogen in soil."
    },
    "mothbeans": {
        "rotation": "Moth Bean → Wheat → Fallow or Moth Bean → Rice → Moong",
        "climate": "Arid region crop. Very drought tolerant. Needs minimal rainfall (30-60 mm), hot temperatures 25-40°C.",
        "profit": "₹20,000-35,000 per acre. Good for dry regions."
    },
    "mungbean": {
        "rotation": "Moong → Rice → Wheat or Moong → Cotton → Wheat",
        "climate": "Short duration crop. Needs moderate rainfall (100-150 mm), warm temperatures 25-35°C.",
        "profit": "₹22,000-38,000 per acre. Quick returns, nitrogen fixer."
    },
    "blackgram": {
        "rotation": "Black Gram → Rice → Wheat or Black Gram → Cotton → Fallow",
        "climate": "Warm season, short duration. Needs 100-150 mm rainfall, temperatures 25-35°C.",
        "profit": "₹24,000-40,000 per acre. Good pulse crop for rotation."
    },
    "lentil": {
        "rotation": "Lentil → Rice → Moong or Lentil → Wheat → Fallow",
        "climate": "Cool season crop. Needs low rainfall (50-100 mm), cool temperatures 15-25°C.",
        "profit": "₹26,000-42,000 per acre. High protein, good market demand."
    },
    "pomegranate": {
        "rotation": "Permanent orchard crop. Intercrop with vegetables in early years.",
        "climate": "Arid/Semi-arid crop. Drought tolerant once established. Needs hot dry summers, mild winters.",
        "profit": "₹1,50,000-3,00,000 per acre after maturity. High value crop."
    },
    "banana": {
        "rotation": "Permanent crop for 3-4 years. Intercrop with vegetables.",
        "climate": "Tropical crop. Needs high rainfall (150-250 mm), high humidity, warm temperatures 25-35°C.",
        "profit": "₹80,000-1,50,000 per acre. Continuous harvest after first year."
    },
    "mango": {
        "rotation": "Permanent orchard. Intercrop with pulses/vegetables in early years.",
        "climate": "Tropical crop. Needs distinct dry season for flowering. Moderate rainfall, hot summers.",
        "profit": "₹1,00,000-2,50,000 per acre after maturity. King of fruits."
    },
    "grapes": {
        "rotation": "Permanent vineyard. Intercrop with vegetables in early years.",
        "climate": "Needs hot dry climate, low humidity during ripening. Moderate winter for dormancy.",
        "profit": "₹2,00,000-5,00,000 per acre. High value export crop."
    },
    "watermelon": {
        "rotation": "Watermelon → Wheat → Moong or Watermelon → Rice → Fallow",
        "climate": "Summer crop. Needs hot temperatures 25-35°C, moderate rainfall, well-drained sandy soil.",
        "profit": "₹40,000-80,000 per acre. Quick returns in 3-4 months."
    },
    "muskmelon": {
        "rotation": "Muskmelon → Wheat → Moong or Muskmelon → Rice → Fallow",
        "climate": "Summer crop. Needs hot dry climate, temperatures 25-35°C, minimal rainfall during fruiting.",
        "profit": "₹35,000-70,000 per acre. Good for summer cultivation."
    },
    "apple": {
        "rotation": "Permanent orchard. Intercrop with vegetables in early years.",
        "climate": "Temperate crop. Needs cold winters (600-1000 chilling hours), moderate summer temperatures.",
        "profit": "₹1,50,000-4,00,000 per acre after maturity. High value crop."
    },
    "orange": {
        "rotation": "Permanent orchard. Intercrop with legumes in early years.",
        "climate": "Subtropical crop. Needs moderate rainfall, temperatures 15-30°C, well-drained soil.",
        "profit": "₹80,000-1,80,000 per acre after maturity. Good juice potential."
    },
    "papaya": {
        "rotation": "Papaya for 3-4 years. Intercrop with vegetables.",
        "climate": "Tropical crop. Needs high rainfall, high humidity, warm temperatures 25-35°C, no frost.",
        "profit": "₹60,000-1,20,000 per acre. Quick fruiting in 9-12 months."
    },
    "coconut": {
        "rotation": "Permanent plantation for 60+ years. Intercrop with spices/vegetables.",
        "climate": "Coastal tropical. Needs high humidity, rainfall 1500+ mm, sandy loam soil, no waterlogging.",
        "profit": "₹40,000-80,000 per acre from coconuts alone. Multiple products possible."
    },
    "cotton": {
        "rotation": "Cotton → Wheat → Moong or Cotton → Chickpea → Fallow",
        "climate": "Kharif crop. Needs warm temperatures 25-35°C, moderate rainfall 100-150 mm, 150-180 frost-free days.",
        "profit": "₹35,000-60,000 per acre. MSP support available."
    },
    "jute": {
        "rotation": "Jute → Rice → Wheat or Jute → Potato → Rice",
        "climate": "Hot humid climate. Needs high rainfall 200+ mm, temperatures 25-35°C, alluvial soil.",
        "profit": "₹25,000-45,000 per acre. Important fiber crop for Bengal region."
    },
    "coffee": {
        "rotation": "Permanent plantation. Shade trees recommended. Intercrop with pepper/cardamom.",
        "climate": "Cool tropical highlands. Needs temperatures 15-28°C, rainfall 1500-2000 mm, shade, well-drained soil.",
        "profit": "₹60,000-1,50,000 per acre after maturity. High value export crop."
    }
}


@app.route("/recommend", methods=["POST"])
def recommend():
    data = request.get_json(force=True)

    N           = float(data.get("N",           90))
    P           = float(data.get("P",           42))
    K           = float(data.get("K",           43))
    temperature = float(data.get("temperature", 24))
    humidity    = float(data.get("humidity",    82))
    ph          = float(data.get("ph",         6.5))
    rainfall    = float(data.get("rainfall",   202))
    location    = data.get("location", "India")

    # ── PRIMARY: ML Model Prediction from Kaggle Dataset ───
    if ML_MODEL is None:
        return jsonify({
            "success": False, 
            "error": "ML Model not available. Please train the model first by running: python train_model.py"
        }), 500

    try:
        import numpy as np
        ml_predicted = ML_MODEL.predict(np.array([[N,P,K,temperature,humidity,ph,rainfall]]))[0]
        print(f"🎯 ML Model Prediction: {ml_predicted}")
    except Exception as e:
        print(f"ML predict error: {e}")
        return jsonify({
            "success": False, 
            "error": f"ML prediction failed: {str(e)}"
        }), 500

    # Get crop info from database
    crop_key = ml_predicted.lower()
    info = CROP_INFO.get(crop_key, {
        "rotation": "Consult local agricultural extension for rotation advice.",
        "climate": f"Based on your parameters (Temp: {temperature}°C, Humidity: {humidity}%, Rainfall: {rainfall}mm)",
        "profit": "Please check current mandi rates for accurate profit estimates."
    })

    return jsonify({
        "success": True,
        "best_crop": f"**{ml_predicted}** (ML Model Prediction from Kaggle Dataset)",
        "rotation": info["rotation"],
        "climate": info["climate"],
        "profit": info["profit"],
        "ml_predicted": ml_predicted,
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
