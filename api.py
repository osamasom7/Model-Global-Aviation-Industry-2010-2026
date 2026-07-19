from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib as jl

app = FastAPI()

# تحميل الملفات
model = jl.load("svm_model.pkl")
scaler = jl.load("scaler.pkl")
cols_to_scale = jl.load("cols_to_scale.pkl")
feature_columns = jl.load("feature_columns.pkl")


class InputData(BaseModel):
    year: int
    month: int
    ask_billions: float
    region: str


@app.get("/")
def home():
    return {
        "message": "Welcome to the SVM Model API!"
    }


@app.post("/predict")
def predict(input_data: InputData):

    # إنشاء DataFrame للبيانات الجديدة
    new_data = pd.DataFrame([
        {
            "year": input_data.year,
            "month": input_data.month,
            "ask_billions": input_data.ask_billions,
            "region": input_data.region
        }
    ])

    # تحويل region إلى One-Hot Encoding
    new_data = pd.get_dummies(
        new_data,
        columns=["region"],
        dtype=int
    )

    # إضافة الأعمدة الناقصة
    for column in feature_columns:

        if column not in new_data.columns:
            new_data[column] = 0

    # حذف أي أعمدة زائدة وترتيب الأعمدة
    new_data = new_data[feature_columns]

    # تطبيق StandardScaler على الأعمدة المطلوبة فقط
    new_data[cols_to_scale] = scaler.transform(
        new_data[cols_to_scale]
    )

    # التنبؤ
    prediction = model.predict(new_data)

    return {
        "predicted_rpk_billions": float(prediction[0])
    }