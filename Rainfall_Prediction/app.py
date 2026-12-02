import joblib
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# Load saved ML model and preprocessor
model = joblib.load("rainfall_model.pkl")
preprocessor = joblib.load("preprocessor.pkl")
print("MODEL LOADED SUCCESSFULLY!")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # 1. Collect all form inputs (match exact names from index.html)
        form_data = request.form.to_dict()

        # 2. Convert into a single-row DataFrame
        input_df = pd.DataFrame([form_data])

        # Convert numeric columns to float (adjust list to match your features)
        numeric_cols = [
            "MinTemp", "MaxTemp", "Rainfall", "Evaporation", "Sunshine",
            "WindGustSpeed", "WindSpeed9am", "WindSpeed3pm",
            "Humidity9am", "Humidity3pm", "Pressure9am", "Pressure3pm",
            "Cloud9am", "Cloud3pm", "Temp9am", "Temp3pm"
        ]
        for col in numeric_cols:
            if col in input_df.columns:
                input_df[col] = pd.to_numeric(input_df[col], errors="coerce")

        # 3. Transform input using your saved preprocessor
        processed_data = preprocessor.transform(input_df)

        # 4. Make prediction
        prediction = model.predict(processed_data)[0]

        # Find the probability index for "Yes" dynamically
        yes_index = list(model.classes_).index("Yes")
        probability = model.predict_proba(processed_data)[0][yes_index] * 100

        result_text = "Rain Expected Tomorrow 🌧️" if prediction == "Yes" else "No Rain Expected Tomorrow ☀️"

        return render_template(
            "index.html",
            prediction_text=result_text,
            probability=f"{probability:.2f}%"
        )

    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)