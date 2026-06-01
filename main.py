import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
from fastapi.middleware.cors import CORSMiddleware
from sklearn.metrics import r2_score
# --- חלק 1: אימון מהיר של המודל (במקום לחפש קבצים) ---
# טעינת הנתונים (ודאי שקובץ ה-CSV נמצא בתיקייה של פייצ'ארם)
df = pd.read_csv('car data.csv')
df = df.dropna()
df_encoded = pd.get_dummies(df, columns=['Fuel_Type', 'Seller_Type', 'Transmission'], drop_first=True)

X = df_encoded.drop(['Car_Name', 'Selling_Price'], axis=1)
y = df_encoded['Selling_Price']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_scaled, y)
# חישוב הדיוק פעם אחת כשהשרת עולה
y_pred = model.predict(X_scaled)
model_accuracy = round(r2_score(y, y_pred) * 100, 1)
print("המודל מוכן לעבודה בתוך השרת!")

# --- חלק 2: השרת (FastAPI) ---
app = FastAPI()
# תוסיפי את הבלוק הזה ממש מתחת ל-app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # מאפשר לכל דף HTML לגשת לשרת
    allow_credentials=True,
    allow_methods=["*"],  # מאפשר את כל סוגי הבקשות (כולל POST)
    allow_headers=["*"],
)
class CarData(BaseModel):
    Year: int
    Present_Price: float
    Kms_Driven: int
    Owner: int
    Fuel_Type_Diesel: int
    Fuel_Type_Petrol: int
    Seller_Type_Individual: int
    Transmission_Manual: int


@app.post("/predict")
def predict(data: CarData):

    print(f"\n--- נתונים שהגיעו מהאתר: שנה={data.Year}, מחיר מקורי={data.Present_Price}, ק מ = {data.Kms_Driven} - --")
    # 1. הכנת הנתונים לחיזוי
    features_list = [data.Year, data.Present_Price, data.Kms_Driven, data.Owner,
                     data.Fuel_Type_Diesel, data.Fuel_Type_Petrol,
                     data.Seller_Type_Individual, data.Transmission_Manual]

    scaled_f = scaler.transform([features_list])
    res = model.predict(scaled_f)


    importances = model.feature_importances_
    feature_names = X.columns

    # יוצרים רשימה של (שם, חשיבות), ממיינים ושולפים את ה-3 הכי גבוהים
    feat_dict = dict(zip(feature_names, importances))
    top_features = sorted(feat_dict.items(), key=lambda x: x[1], reverse=True)[:1]


    hebrew_names = {
        "Year": "שנת הרכב",
        "Present_Price": "מחיר מקורי",
        "Kms_Driven": "קילומטראז'",
        "Owner": "מספר בעלים",
        "Fuel_Type_Diesel": "סוג דלק (דיזל)",
        "Fuel_Type_Petrol": "סוג דלק (בנזין)",
        "Seller_Type_Individual": "סוג מוכר",
        "Transmission_Manual": "תיבת הילוכים"
    }

    top_feats_heb = [hebrew_names.get(f[0], f[0]) for f in top_features]

    return {
        "prediction": round(float(res[0]), 2),
        "accuracy": model_accuracy,
        "top_impact": top_feats_heb  # שולחים את הרשימה חזרה לאתר
    }

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)