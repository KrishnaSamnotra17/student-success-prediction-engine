# Student Success Prediction Engine

An end-to-end Data Science and Machine Learning project for predicting student academic risk.

## Features
- Data preprocessing
- Feature engineering
- Model training and evaluation
- Single student prediction
- Batch CSV upload prediction
- Dashboard with prediction summary
- Recommendation engine

## Project Flow
1. Prepare raw data
2. Preprocess data
3. Engineer new features
4. Train classification model
5. Save model artifacts
6. Run Flask app for predictions

## Run
```bash
pip install -r requirements.txt
python src/train_model.py
python src/evaluate_model.py
python app.py
```

Open:
`http://127.0.0.1:5000`