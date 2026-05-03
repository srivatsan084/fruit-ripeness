# Fruit Ripeness

A starter fruit ripeness scanner with a FastAPI backend and static frontend.

## Project Structure

- `frontend/` contains the upload UI, result renderer, dashboard, and styles.
- `backend/` contains the FastAPI routes, image preprocessing, model adapter, and shelf-life calculator.
- `ml_models/` contains placeholder model artifacts, a label map, and a retraining stub.
- `data/` contains ETL and database schema starters.

## Run Locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

Then open `frontend/index.html` in a browser.

## Getting the Model

1. Install kaggle CLI: `pip install kaggle`
2. Set up `kaggle.json` API key from https://www.kaggle.com/settings
3. Train and export the ONNX model: `python ml_models/train.py`

The training script downloads the Kaggle dataset `sriramr/fruits-fresh-and-rotten-for-classification`, trains a six-class MobileNetV3 classifier for fresh/rotten apples, bananas, and oranges, and saves the final model to `ml_models/freshness_classifier.onnx`.

## Notes

The included `.h5` and `.pt` files are placeholders from the starter project. The backend now uses `ml_models/freshness_classifier.onnx` for real ML inference.
