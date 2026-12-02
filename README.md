# Cloud-Native AI Systems — Local Demo

This is a runnable **demonstration codebase** based on the architecture and
algorithm settings described in the training report. It includes a Random Forest
classifier served through FastAPI.

## Important accuracy note
The report describes Logistic Regression, Decision Tree and Random Forest
comparison, and uses the Random Forest as the deployed model. The report's
feature names are placeholders (`feature_1` ... `feature_4`) and its database
sync call is commented/mock logic. The original dataset and trained `.pkl`
artifacts were not supplied with the report. Therefore this package generates
a clearly labelled synthetic demo dataset so you can run and demonstrate the
workflow; it does not reproduce the original dataset, original scores, or a
real cloud database integration.

## Requirements
- Python 3.10 or newer
- Internet connection for installing Python packages

## Install and run (Windows)
Open Command Prompt or PowerShell inside this folder:

```bash
py -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_model.py
uvicorn main:app --reload
```

## Install and run (macOS / Linux)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_model.py
uvicorn main:app --reload
```

Keep the server terminal running. Open:
- API home: http://127.0.0.1:8000/
- Interactive Swagger UI: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

## Test the prediction endpoint
In Swagger UI:
1. Expand `POST /predict`.
2. Click **Try it out**.
3. Paste the contents of `sample_request.json`.
4. Click **Execute**.

Or use curl:
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"user_id":"demo_user_001","feature_1":0.75,"feature_2":-1.2,"feature_3":1.5,"feature_4":0.3}'
```

## What to explain in viva
- Algorithms compared in the report: Logistic Regression, Decision Tree,
  Random Forest.
- Model exposed by the API in this demo: RandomForestClassifier.
- `n_estimators=100`: 100 decision trees in the forest.
- `random_state=42`: reproducible training/demo results.
- `train_model.py`: trains and serializes the model using Joblib.
- `main.py`: loads the saved model at startup and serves `/predict`.
- Pydantic validates incoming JSON; NumPy creates the 2D feature array.
- `predict()` returns the predicted class; `predict_proba()` returns class
  probabilities; the maximum is returned as a confidence score.
- Middleware adds `X-Process-Time` to each response.

## Honest project-status statement
"This is the local runnable demonstration of the architecture. The report's
database synchronization line is commented out/mock logic, so this demo does
not connect to a persistent cloud database. A real cloud deployment and
database integration would be the next step."

## To use your actual project data
Replace the synthetic `make_classification(...)` block in `train_model.py`
with loading and preprocessing of the original CSV. Use the exact same feature
order and encoding used during training when sending API requests. Do not
reuse this demo model's predictions as original project results.
