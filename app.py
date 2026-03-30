from flask import Flask, request, jsonify, render_template
import pickle

app = Flask(__name__)

# Load model
model = pickle.load(open("model/model.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    hours = float(data['hours'])

    result = model.predict([[hours]])[0]

    return jsonify({"prediction": int(result)})

if __name__ == "__main__":
    app.run(debug=True)