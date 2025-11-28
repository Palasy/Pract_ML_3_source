from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Telco Churn Prediction API")

# загружаем пайплайн (preprocessor + LogisticRegression)
model = joblib.load("best_logistic_model.pkl")


class CustomerInput(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df["AvgMonthlyCharge"] = df["TotalCharges"] / df["tenure"].replace(0, 1)
    df["HasDependents"] = (df["Dependents"] == "Yes").astype(int)
    df["LongTermCustomer"] = (df["tenure"] >= 24).astype(int)
    return df

@app.get("/", response_class=HTMLResponse)
async def index():
    return """
    <html>
      <head>
        <title>Telco Churn Demo</title>
        <style>
          body {
            font-family: system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
            background: #f3f4f6;
            display: flex;
            justify-content: center;
            align-items: flex-start;
            padding-top: 40px;
          }
          .card {
            background: white;
            padding: 24px 32px;
            border-radius: 12px;
            box-shadow: 0 10px 25px rgba(15, 23, 42, 0.1);
            width: 420px;
          }
          h1 {
            margin-top: 0;
            margin-bottom: 4px;
            font-size: 24px;
            color: #111827;
          }
          .subtitle {
            margin-top: 0;
            margin-bottom: 20px;
            font-size: 14px;
            color: #6b7280;
          }
          label {
            display: block;
            font-size: 14px;
            color: #374151;
            margin-bottom: 4px;
          }
          input, select {
            width: 100%;
            padding: 6px 8px;
            font-size: 14px;
            border-radius: 6px;
            border: 1px solid #d1d5db;
            box-sizing: border-box;
          }
          .field {
            margin-bottom: 12px;
          }
          button {
            margin-top: 8px;
            width: 100%;
            padding: 8px 10px;
            font-size: 15px;
            border-radius: 8px;
            border: none;
            cursor: pointer;
            background: #2563eb;
            color: white;
          }
          button:hover {
            background: #1d4ed8;
          }
          .hint {
            font-size: 12px;
            color: #9ca3af;
            margin-top: 4px;
          }
        </style>
      </head>
      <body>
        <div class="card">
          <h1>Churn prediction</h1>
          <p class="subtitle">Пример сервиса для прогноза оттока клиентов телеком-компании.</p>
          <form action="/predict_form" method="post">
            
            <div class="field">
              <label>Gender</label>
              <select name="gender">
                <option value="Female">Female</option>
                <option value="Male">Male</option>
              </select>
            </div>

            <div class="field">
              <label>SeniorCitizen (0 = No, 1 = Yes)</label>
              <input type="number" name="SeniorCitizen" value="0" min="0" max="1">
            </div>

            <div class="field">
              <label>Partner</label>
              <select name="Partner">
                <option value="Yes">Yes</option>
                <option value="No">No</option>
              </select>
            </div>

            <div class="field">
              <label>Dependents</label>
              <select name="Dependents">
                <option value="Yes">Yes</option>
                <option value="No">No</option>
              </select>
            </div>

            <div class="field">
              <label>Tenure (months)</label>
              <input type="number" name="tenure" value="12" min="0">
            </div>

            <div class="field">
              <label>MonthlyCharges</label>
              <input type="number" step="0.01" name="MonthlyCharges" value="70.0">
            </div>

            <div class="field">
              <label>TotalCharges</label>
              <input type="number" step="0.01" name="TotalCharges" value="840.0">
              
            </div>

            <!-- фиксируем остальные поля, чтобы не усложнять форму -->
            <input type="hidden" name="PhoneService" value="Yes">
            <input type="hidden" name="MultipleLines" value="No">
            <input type="hidden" name="InternetService" value="DSL">
            <input type="hidden" name="OnlineSecurity" value="No">
            <input type="hidden" name="OnlineBackup" value="No">
            <input type="hidden" name="DeviceProtection" value="No">
            <input type="hidden" name="TechSupport" value="No">
            <input type="hidden" name="StreamingTV" value="No">
            <input type="hidden" name="StreamingMovies" value="No">
            <input type="hidden" name="Contract" value="Month-to-month">
            <input type="hidden" name="PaperlessBilling" value="Yes">
            <input type="hidden" name="PaymentMethod" value="Electronic check">

            <button type="submit">Predict churn</button>
          </form>
        </div>
      </body>
    </html>
    """


@app.post("/predict_form", response_class=HTMLResponse)
async def predict_form(request: Request):
    form = await request.form()
    data_dict = {k: form[k] for k in form.keys()}

    data_dict["SeniorCitizen"] = int(data_dict["SeniorCitizen"])
    data_dict["tenure"] = int(data_dict["tenure"])
    data_dict["MonthlyCharges"] = float(data_dict["MonthlyCharges"])
    data_dict["TotalCharges"] = float(data_dict["TotalCharges"])

    df = pd.DataFrame([data_dict])
    df = add_engineered_features(df)

    proba = model.predict_proba(df)[0, 1]
    pred = int(proba >= 0.5)

    text = "Client will LEAVE" if pred == 1 else "Client will STAY"
    color = "#dc2626" if pred == 1 else "#16a34a"

    return f"""
    <html>
      <head>
        <title>Telco Churn Result</title>
        <style>
          body {{
            font-family: system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
            background: #f3f4f6;
            display: flex;
            justify-content: center;
            align-items: flex-start;
            padding-top: 40px;
          }}
          .card {{
            background: white;
            padding: 24px 32px;
            border-radius: 12px;
            box-shadow: 0 10px 25px rgba(15, 23, 42, 0.1);
            width: 420px;
            text-align: center;
          }}
          .result {{
            font-size: 22px;
            font-weight: 600;
            color: {color};
            margin-bottom: 8px;
          }}
          .prob {{
            font-size: 16px;
            color: #374151;
            margin-bottom: 20px;
          }}
          a {{
            display: inline-block;
            margin-top: 8px;
            text-decoration: none;
            color: white;
            background: #2563eb;
            padding: 8px 14px;
            border-radius: 8px;
          }}
          a:hover {{
            background: #1d4ed8;
          }}
        </style>
      </head>
      <body>
        <div class="card">
          <div class="result">{text}</div>
          <div class="prob">Churn probability: {proba:.3f}</div>
          <a href="/">Back</a>
        </div>
      </body>
    </html>
    """
