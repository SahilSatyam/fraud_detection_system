import os
import pandas as pd
import numpy as np
import json
import redis
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
from xgboost import XGBClassifier
from dotenv import load_dotenv

load_dotenv()

# Configuration
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_DB = int(os.getenv("REDIS_DB", 0))

MODEL_PATH = "models/xgb_fraud_model.json"
FEATURE_NAMES_PATH = "models/feature_names.pkl"
MOCK_REDIS_PATH = "data/processed/mock_redis.json"

app = FastAPI(title="Fraud Detection Real-Time Scoring API", version="1.0.0")

# Global variables for model and database
xgb_model = None
feature_names = []
redis_client = None
local_mock_db = {}
use_mock = True

class Transaction(BaseModel):
    txn_id: str
    sender_id: str
    receiver_id: str
    amount: float
    timestamp: str

@app.on_event("startup")
def startup_event():
    global xgb_model, feature_names, redis_client, local_mock_db, use_mock
    
    # 1. Load XGBoost Model
    if not os.path.exists(MODEL_PATH) or not os.path.exists(FEATURE_NAMES_PATH):
        print(f"[ERROR] Model files not found! Please run src/model.py first.")
        raise RuntimeError("Model files not found.")
        
    xgb_model = XGBClassifier()
    xgb_model.load_model(MODEL_PATH)
    feature_names = joblib.load(FEATURE_NAMES_PATH)
    
    print(f"[INFO] Loaded XGBoost model from {MODEL_PATH}")
    print(f"[INFO] Expected features: {feature_names}")
    
    # 2. Connect to Redis or load mock JSON
    try:
        redis_client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB, socket_timeout=2)
        redis_client.ping()
        use_mock = False
        print("[INFO] Connected successfully to Redis Feature Store!")
    except Exception as e:
        print(f"[WARNING] Redis connection failed: {e}. Falling back to offline local JSON database.")
        use_mock = True
        
        if os.path.exists(MOCK_REDIS_PATH):
            with open(MOCK_REDIS_PATH, 'r') as f:
                local_mock_db = json.load(f)
            print(f"[INFO] Loaded mock feature store from {MOCK_REDIS_PATH} with {len(local_mock_db)} records.")
        else:
            print(f"[WARNING] {MOCK_REDIS_PATH} not found. Starting with empty mock datastore.")
            local_mock_db = {}

def get_user_features(user_id: str) -> dict:
    """Retrieves user features from active datastore (Redis or JSON)."""
    global redis_client, local_mock_db, use_mock
    key = f"user:features:{user_id}"
    
    if not use_mock:
        try:
            raw_feats = redis_client.hgetall(key)
            if raw_feats:
                # Convert bytes to string keys/values
                feats = {k.decode('utf-8'): v.decode('utf-8') for k, v in raw_feats.items()}
                # Convert data types back to numbers
                for k, v in feats.items():
                    if k in ['user_id', 'name', 'receivers_list', 'senders_list']:
                        continue
                    if k in ['community_id', 'unique_senders', 'unique_receivers', 'device_sharing_count', 'in_money_loop', 'is_potential_mule', 'is_fraud']:
                        feats[k] = int(v)
                    else:
                        feats[k] = float(v)
                return feats
        except Exception as e:
            print(f"[WARNING] Redis retrieval error: {e}. Falling back to mock memory.")
            
    # Try mock local db
    if key in local_mock_db:
        # Deep copy to avoid in-place reference issues
        feats = dict(local_mock_db[key])
        # Ensure numerical types are correct
        for k, v in feats.items():
            if k in ['user_id', 'name', 'receivers_list', 'senders_list']:
                continue
            if k in ['community_id', 'unique_senders', 'unique_receivers', 'device_sharing_count', 'in_money_loop', 'is_potential_mule', 'is_fraud']:
                feats[k] = int(v)
            else:
                feats[k] = float(v)
        return feats
        
    # Return default blank features if user is new/unknown
    return {
        'user_id': user_id,
        'name': f"Unknown User {user_id[:8]}",
        'pagerank': 0.0,
        'community_id': -1,
        'unique_senders': 0,
        'total_in': 0.0,
        'max_in': 0.0,
        'unique_receivers': 0,
        'total_out': 0.0,
        'max_out': 0.0,
        'device_sharing_count': 0,
        'pass_through_ratio': 0.0,
        'net_balance_diff': 0.0,
        'is_potential_mule': 0,
        'in_money_loop': 0,
        'is_fraud': 0,
        'senders_list': "",
        'receivers_list': ""
    }

def save_user_features(user_id: str, feats: dict):
    """Saves updated user features to active datastore (Redis or JSON)."""
    global redis_client, local_mock_db, use_mock
    key = f"user:features:{user_id}"
    
    # Store clean serializable items
    clean_feats = {}
    for k, v in feats.items():
        if pd.isna(v):
            clean_feats[k] = 0.0
        elif isinstance(v, (int, np.integer)):
            clean_feats[k] = int(v)
        elif isinstance(v, (float, np.floating)):
            clean_feats[k] = float(v)
        else:
            clean_feats[k] = str(v)
            
    if not use_mock:
        try:
            redis_client.hset(key, mapping=clean_feats)
            return
        except Exception as e:
            print(f"[WARNING] Redis write error: {e}. Switching to mock JSON.")
            
    # Mock fallback write
    local_mock_db[key] = clean_feats
    try:
        # Write to JSON file to share states across processes
        with open(MOCK_REDIS_PATH, 'w') as f:
            json.dump(local_mock_db, f, indent=4)
    except Exception as e:
        print(f"[ERROR] Mock JSON file write error: {e}")

def update_derived_features(feats: dict) -> dict:
    """Recalculates velocity and profiling features based on updated transaction aggregates."""
    # 1. Pass-through ratio (outflow / inflow)
    feats['pass_through_ratio'] = feats['total_out'] / (feats['total_in'] + 1e-5)
    feats['pass_through_ratio'] = min(feats['pass_through_ratio'], 100.0)
    
    # 2. Net balance diff
    feats['net_balance_diff'] = feats['total_in'] - feats['total_out']
    
    # 3. Mule profiling flag
    if feats['pass_through_ratio'] >= 0.8 and feats['pass_through_ratio'] <= 1.2 and feats['total_in'] > 1000:
        feats['is_potential_mule'] = 1
    else:
        feats['is_potential_mule'] = 0
        
    return feats

def score_user(feats: dict) -> float:
    """Formats features and performs inference using the XGBoost model."""
    global xgb_model, feature_names
    
    # Construct a 1-row DataFrame aligned perfectly with training feature order
    model_input = {}
    for col in feature_names:
        model_input[col] = [feats.get(col, 0.0)]
        
    df_input = pd.DataFrame(model_input)
    
    # Model predict probability
    prob = xgb_model.predict_proba(df_input)[0, 1]
    return float(prob)

@app.get("/health")
def health_check():
    """Service health and connection check."""
    global xgb_model, use_mock
    return {
        "status": "healthy",
        "model_loaded": xgb_model is not None,
        "feature_store": "Redis" if not use_mock else "Local JSON Cache"
    }

@app.post("/score")
def score_transaction(txn: Transaction):
    """
    Accepts a transaction, updates sender/receiver velocity metrics in the feature store,
    performs dual-node XGBoost inference, and outputs suspicious alerts.
    """
    global xgb_model
    if xgb_model is None:
        raise HTTPException(status_code=500, detail="Machine learning model is not initialized.")
        
    sender_id = txn.sender_id
    receiver_id = txn.receiver_id
    amount = txn.amount
    
    # 1. Retrieve current features
    sender_feats = get_user_features(sender_id)
    receiver_feats = get_user_features(receiver_id)
    
    # 2. Update SENDER aggregate metrics (Outflow)
    sender_feats['total_out'] += amount
    sender_feats['max_out'] = max(sender_feats['max_out'], amount)
    
    # Update unique receivers list
    senders_receivers_str = sender_feats.get('receivers_list', "")
    receivers_set = set(senders_receivers_str.split(',')) if senders_receivers_str else set()
    if receiver_id not in receivers_set:
        receivers_set.add(receiver_id)
        sender_feats['receivers_list'] = ','.join(receivers_set)
    sender_feats['unique_receivers'] = len(receivers_set)
    
    # Recalculate derived
    sender_feats = update_derived_features(sender_feats)
    
    # 3. Update RECEIVER aggregate metrics (Inflow)
    receiver_feats['total_in'] += amount
    receiver_feats['max_in'] = max(receiver_feats['max_in'], amount)
    
    # Update unique senders list
    receivers_senders_str = receiver_feats.get('senders_list', "")
    senders_set = set(receivers_senders_str.split(',')) if receivers_senders_str else set()
    if sender_id not in senders_set:
        senders_set.add(sender_id)
        receiver_feats['senders_list'] = ','.join(senders_set)
    receiver_feats['unique_senders'] = len(senders_set)
    
    # Recalculate derived
    receiver_feats = update_derived_features(receiver_feats)
    
    # 4. Score BOTH Sender and Receiver
    sender_prob = score_user(sender_feats)
    receiver_prob = score_user(receiver_feats)
    
    # 5. Save updated features back to the database
    save_user_features(sender_id, sender_feats)
    save_user_features(receiver_id, receiver_feats)
    
    # 6. Flag & Alert determination
    sender_flag = 1 if sender_prob >= 0.50 else 0
    receiver_flag = 1 if receiver_prob >= 0.50 else 0
    
    alerts = []
    
    # Pattern Alerts
    if sender_flag == 1 and sender_feats['pass_through_ratio'] >= 0.8:
        alerts.append({
            "type": "SUSPECTED_ACTIVE_MULE",
            "message": f"Sender {sender_id[:8]} shows highly volatile outflow velocity (pass-through: {sender_feats['pass_through_ratio']:.2f})."
        })
        
    if receiver_flag == 1 and receiver_feats.get('in_money_loop', 0) == 1:
        alerts.append({
            "type": "COLLUSIVE_LOOP_CASHOUT",
            "message": f"Receiver {receiver_id[:8]} belongs to a identified Strongly Connected Money Cycle."
        })
        
    if (sender_flag == 1 or receiver_flag == 1) and amount > 4000:
        alerts.append({
            "type": "HIGH_VALUE_EXFILTRATION",
            "message": f"High value transfer (Rs. {amount:.2f}) associated with high-risk flagged node."
        })
        
    is_fraud_flag = 1 if (sender_flag == 1 or receiver_flag == 1 or len(alerts) > 0) else 0
    
    return {
        "txn_id": txn.txn_id,
        "sender_id": sender_id,
        "receiver_id": receiver_id,
        "amount": amount,
        "is_fraud_alert": is_fraud_flag,
        "sender_fraud_prob": round(sender_prob, 4),
        "sender_flag": sender_flag,
        "receiver_fraud_prob": round(receiver_prob, 4),
        "receiver_flag": receiver_flag,
        "alerts": alerts
    }

if __name__ == "__main__":
    uvicorn.run("realtime_api:app", host="127.0.0.1", port=8000, reload=False)
