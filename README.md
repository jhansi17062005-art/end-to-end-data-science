# Iris Flower Prediction Project

This project demonstrates a full data science pipeline from data collection and preprocessing to model training and deployment using Flask.

## Project Structure

- `model_training.py`: Script to load the Iris dataset, train a RandomForest model, evaluate it, and save the model.
- `iris_model.pkl`: Serialized trained model.
- `app.py`: Flask API to serve the model for predictions.
- `requirements.txt`: Python dependencies.

## Setup Instructions

1. Create a virtual environment (recommended):

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Training the Model

Run the training script to train and save the model:

```bash
python model_training.py
```

This will output the accuracy on the test set and save the model to `iris_model.pkl`.

## Running the API

Start the Flask API server:

```bash
$env:FLASK_ENV="development"; flask run
```

The API will be available at `http://127.0.0.1:5000/`.

### Endpoints

- `GET /`: Returns a simple welcome message.
- `POST /predict`: Accepts JSON with a `features` key containing a list of 4 numeric values representing iris flower features. Returns the predicted class.

Example request:

```bash
curl -X POST -H "Content-Type: application/json" -d '{"features": [5.1, 3.5, 1.4, 0.2]}' http://127.0.0.1:5000/predict
```

Example response:

```json
{"prediction": 0}
```

## Optional Frontend

You can create a simple frontend to interact with the API (not included).

## License

MIT License
