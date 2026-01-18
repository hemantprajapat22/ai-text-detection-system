from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""
    if request.method == "POST":
        text = request.form["text"]
        text_vec = vectorizer.transform([text])
        result = model.predict(text_vec)

        if result[0] == 1:
            prediction = "🤖 AI Generated Text"
        else:
            prediction = "👤 Human Written Text"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
