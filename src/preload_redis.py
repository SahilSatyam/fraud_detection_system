import os
import pandas as pd
import json
import redis
import numpy as np
from dotenv import load_dotenv

load_dotenv()

# Configuration
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_DB = int(os.getenv("REDIS_DB", 0))

FEATURES_CSV_PATH = "data/processed/features.csv"
MOCK_REDIS_PATH = "data/processed/mock_redis.json"

def get_redis_client():
    """Attempts to connect to Redis and ping the server."""
    try:
        r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB, socket_timeout=2)
        r.ping()
        return r
    except Exception as e:
        print(f"[WARNING] Redis connection failed: {e}")
        return None

def preload_features():
    """Loads features from CSV and populates Redis or falls back to a local JSON file."""
    if not os.path.exists(FEATURES_CSV_PATH):
        raise FileNotFoundError(f"Feature matrix not found at {FEATURES_CSV_PATH}. Run features.py first.")
        
    df = pd.read_csv(FEATURES_CSV_PATH)
    print(f"[INFO] Loaded feature matrix with {len(df)} users from {FEATURES_CSV_PATH}")
    
    # 1. Prepare JSON dictionary for mock fallback
    # This enables offline execution across independent processes by loading/saving a shared JSON file
    mock_db = {}
    
    # Try connecting to Redis
    r = get_redis_client()
    
    redis_online = r is not None
    if redis_online:
        print("[INFO] Redis server detected! Preloading keys into Redis Hashes...")
    else:
        print("[INFO] Redis offline. Preparing JSON file for mock offline datastore...")
        
    # Iterate and upload/save
    for _, row in df.iterrows():
        user_id = str(row['user_id'])
        # Convert row values to a dictionary of strings/numbers
        user_data = row.to_dict()
        user_data['user_id'] = user_id
        
        # Ensure all types are JSON serializable
        formatted_data = {}
        for k, v in user_data.items():
            if pd.isna(v):
                formatted_data[k] = 0.0
            elif isinstance(v, (int, np.integer)):
                formatted_data[k] = int(v)
            elif isinstance(v, (float, np.floating)):
                formatted_data[k] = float(v)
            else:
                formatted_data[k] = str(v)
                
        # Save to local mock dict
        mock_db[f"user:features:{user_id}"] = formatted_data
        
        # Save to Redis
        if redis_online:
            try:
                # Store as Redis Hash
                r.hset(f"user:features:{user_id}", mapping=formatted_data)
            except Exception as ex:
                print(f"[ERROR] Failed to save user {user_id} to Redis: {ex}")
                redis_online = False  # Switch to local fallback if connection breaks
                
    # 2. Always write mock_redis.json for offline testing
    os.makedirs(os.path.dirname(MOCK_REDIS_PATH), exist_ok=True)
    with open(MOCK_REDIS_PATH, 'w') as f:
        json.dump(mock_db, f, indent=4)
    print(f"[SUCCESS] Offline feature store saved locally to {MOCK_REDIS_PATH}")
    
    if redis_online:
        print(f"[SUCCESS] Redis database populated successfully with {len(df)} user keys!")
    else:
        print("[SUCCESS] Local offline JSON database initialized successfully!")

if __name__ == "__main__":
    preload_features()
