from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import pandas as pd
import numpy as np
import pickle
import tensorflow as tf
import os

app = FastAPI(title="ERP Sales Forecasting API")

# Add CORS for Dashboard Frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Global Variables for In-Memory Storage ---
live_data_store = []
simulated_inventory = 1000.0
safety_stock = 200.0

# --- Load Models and Data on Startup ---
@app.on_event("startup")
def load_assets():
    global xgb_model, lstm_model, scaler_X, scaler_y, live_data_store
    
    print("🤖 Loading pre-trained AI models into memory...")
    # Load XGBoost
    with open(os.path.join("models", "xgb_model.pkl"), "rb") as f:
        xgb_model = pickle.load(f)
        
    # Load LSTM
    lstm_model = tf.keras.models.load_model(os.path.join("models", "lstm_model.keras"))
    
    # Load Scalers
    with open(os.path.join("models", "scaler_X.pkl"), "rb") as f:
        scaler_X = pickle.load(f)
    with open(os.path.join("models", "scaler_y.pkl"), "rb") as f:
        scaler_y = pickle.load(f)
        
    # Load Initial Baseline Data
    df = pd.read_csv("initial_data.csv")
    live_data_store = df.to_dict(orient="records")
    print("✅ All assets loaded successfully. API is ready!")

class NewRecord(BaseModel):
    date: str
    actual_sales: float
    sell_price: float
    event_name_1: int
    weekday: int
    month: int
    year: int

class RestockOrder(BaseModel):
    quantity: float

@app.get("/api/forecast")
def get_sales_forecast():
    global simulated_inventory
    latest_pred = live_data_store[-1]['predicted_sales']
    needed_stock = float(latest_pred) + float(safety_stock)
    needs_reorder = bool(simulated_inventory < needed_stock)
    suggested_qty = float(max(0.0, needed_stock - simulated_inventory)) if needs_reorder else 0.0
    
    return {
        "status": "success",
        "department": "HOBBIES_1",
        "inventory": {
            "current_stock": float(simulated_inventory),
            "safety_stock": float(safety_stock),
            "status": "Critical" if needs_reorder else "Healthy"
        },
        "ai_recommendation": {
            "tomorrow_prediction": float(latest_pred),
            "needs_reorder": needs_reorder,
            "suggested_purchase_quantity": float(suggested_qty)
        },
        "total_days": len(live_data_store),
        "data": live_data_store
    }

@app.post("/api/add-record")
def add_new_record(record: NewRecord):
    global live_data_store, simulated_inventory
    try:
        input_features = np.array([[record.sell_price, record.event_name_1, record.weekday, record.month, record.year]])
        input_scaled = scaler_X.transform(input_features)
        
        xgb_pred_scaled = xgb_model.predict(input_scaled)
        input_reshaped = input_scaled.reshape((input_scaled.shape[0], 1, input_scaled.shape[1]))
        lstm_res_pred_scaled = lstm_model(input_reshaped, training=False).numpy().flatten()
        
        final_pred_scaled = xgb_pred_scaled + lstm_res_pred_scaled
        predicted_sales = scaler_y.inverse_transform(final_pred_scaled.reshape(-1, 1)).flatten()[0]
        
        clean_actual = round(float(record.actual_sales), 2)
        clean_predicted = round(float(max(0.0, predicted_sales)), 2)
        
        new_point = {
            'date': record.date,
            'actual_sales': clean_actual,
            'predicted_sales': clean_predicted
        }
        live_data_store.append(new_point)
        simulated_inventory = max(0.0, simulated_inventory - clean_actual)
        
        return {
            "status": "success", 
            "message": "Record added successfully!", 
            "new_inventory": float(simulated_inventory),
            "added_point": new_point
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/restock")
def restock_inventory(order: RestockOrder):
    global simulated_inventory
    simulated_inventory += float(order.quantity)
    return {"status": "success", "new_inventory": float(simulated_inventory)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)