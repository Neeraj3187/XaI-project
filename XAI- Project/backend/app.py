from flask import Flask, render_template, request, jsonify, redirect
import pickle
import pandas as pd
import shap
import sqlite3

app = Flask(__name__,
            template_folder="../templates",
            static_folder="../static")

model = pickle.load(open("model.pkl", "rb"))
explainer = shap.TreeExplainer(model)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        conn = sqlite3.connect("users.db")
        c = conn.cursor()

        c.execute("SELECT * FROM users WHERE username=? AND password=?",
                  (username, password))
        user = c.fetchone()
        conn.close()

        if user:
            return redirect("/dashboard")
        else:
            return "Invalid credentials"

    return render_template("login.html")

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    df = pd.DataFrame([data])

    prediction = int(model.predict(df)[0])
    probability = model.predict_proba(df)[0].tolist()

    shap_values = explainer.shap_values(df)

    return jsonify({
        "prediction": prediction,
        "probability": probability,
        "shap": shap_values[0].tolist(),
        "features": df.columns.tolist()
    })

if __name__ == "__main__":
    app.run(debug=True)