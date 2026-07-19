# Global Aviation Industry 2010-2026

This project aims to build a machine learning model to predict RPK (Revenue Passenger Kilometers) using global aviation industry data from 2010 to 2026. A Support Vector Regression (SVR) model is trained and exposed through an API using FastAPI.

## Project Overview

The project performs the following steps:
- Reads passenger traffic data from a CSV file
- Preprocesses the data and converts categorical variables such as region into numeric form using One-Hot Encoding
- Standardizes the features using StandardScaler
- Trains an SVM model to predict rpk_billions
- Saves the trained model and related parameters as .pkl files
- Runs an API service to receive requests and return predictions

## Project Structure

### Main Files
- api.py: API file for prediction using FastAPI
- mine.py: Model training and data preparation script
- passenger_traffic.csv: Dataset used for training
- requirements.txt: Required libraries for running the project
- svm_model.pkl: Trained model
- scaler.pkl: Scaling object used for preprocessing
- cols_to_scale.pkl: Names of the columns that were scaled
- feature_columns.pkl: Column names required for prediction input

## Requirements

Make sure Python 3.9 or higher is installed, then run:

```bash
pip install -r requirements.txt
```

## Required Libraries

The project requires:
- fastapi
- uvicorn
- numpy
- scikit-learn
- joblib
- pydantic

## How to Run the Project

### 1) Train the Model
If you want to retrain the model from scratch:

```bash
python mine.py
```

This script will:
- Read the data from passenger_traffic.csv
- Train the model
- Save the following files:
  - svm_model.pkl
  - scaler.pkl
  - cols_to_scale.pkl
  - feature_columns.pkl

### 2) Run the Server
To start the API service:

```bash
uvicorn api:app --reload
```

After launching the server, you can access:
- http://127.0.0.1:8000
- http://127.0.0.1:8000/docs

## API Interface

### Home Page
```http
GET /
```

Expected response:
```json
{
  "message": "Welcome to the SVM Model API!"
}
```

### Prediction
```http
POST /predict
```

### Example Input JSON
```json
{
  "year": 2025,
  "month": 6,
  "ask_billions": 120.5,
  "region": "North America"
}
```

### Example curl Request
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "year": 2025,
    "month": 6,
    "ask_billions": 120.5,
    "region": "North America"
  }'
```

### Example Response
```json
{
  "predicted_rpk_billions": 123.45
}
```

## Model Explanation

An SVM model was used to predict the target based on the following features:
- year
- month
- ask_billions
- region

### Preprocessing Steps
1. Unnecessary columns such as year_month and load_factor_pct were removed
2. The region column was converted into numeric columns using One-Hot Encoding
3. StandardScaler was applied to the main numeric features
4. The SVR model was trained with the following parameters:
   - C = 150
   - gamma = 0.01
   - epsilon = 0.1

## Important Notes

- The project should be run from the main folder so the .pkl files load correctly
- If you encounter an error finding the files, make sure mine.py has been run first
- You can modify the parameters in mine.py to try a different model configuration

## Upload to GitHub

If you want to upload the project to GitHub, you can follow these steps:

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin <repository_url>
git push -u origin main
```

## Arabic Summary

هذا المشروع هو مشروع عملي في مجال الذكاء الاصطناعي وتحليل البيانات، ويهدف إلى التنبؤ بقيمة RPK باستخدام نموذج SVM مع واجهة API جاهزة. يمكن تطويره لاحقًا بإضافة:
- واجهة ويب
- قاعدة بيانات
- تحسين النموذج باستخدام Grid Search
- دعم تنبؤات لأكثر من منطقة أو مدينة

## Quick Summary

This project includes:
- An aviation demand prediction model
- A ready-to-use API
- A project that can be easily uploaded to GitHub
