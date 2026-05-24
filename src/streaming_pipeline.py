import os
import time
import pandas as pd
import json
import requests
import threading
import queue
import sys
from datetime import datetime

# Load configuration and mock fallbacks
RAW_TXN_PATH = "data/raw/transactions.csv"
API_URL = "http://127.0.0.1:8000"

# Thread-safe queue for mock streaming
mock_stream_queue = queue.Queue()
running = True

# Metrics state
stats = {
    "total_processed": 0,
    "total_alerts": 0,
    "active_mules": 0,
    "loop_cashouts": 0,
    "high_value_exfil": 0
}
stats_lock = threading.Lock()

def check_api_health():
    """Checks if the FastAPI server is running locally."""
    try:
        r = requests.get(f"{API_URL}/health", timeout=1)
        if r.status_code == 200:
            return True
    except Exception:
        pass
    return False

def check_kafka_connection():
    """Checks if Kafka broker is reachable."""
    try:
        from confluent_kafka.admin import AdminClient
        admin = AdminClient({'bootstrap.servers': 'localhost:9092'})
        # Try fetching cluster metadata with timeout
        cluster_meta = admin.list_topics(timeout=2)
        if cluster_meta.brokers:
            return True
    except Exception:
        pass
    return False

def producer_thread_mock(df, delay_sec=0.2):
    """Offline Producer: Simulates live ingestion using a thread-safe Queue."""
    global running
    print("[PRODUCER] Ingestion simulator started. Pushing transaction events...")
    
    # Iterate and push to queue
    for _, row in df.iterrows():
        if not running:
            break
            
        txn_event = {
            "txn_id": str(row['txn_id']),
            "sender_id": str(row['sender_id']),
            "receiver_id": str(row['receiver_id']),
            "amount": float(row['amount']),
            "timestamp": str(row['timestamp'])
        }
        
        mock_stream_queue.put(txn_event)
        time.sleep(delay_sec)
        
    print("[PRODUCER] Ingestion simulator finished.")

def consumer_thread_mock(use_api=True, api_score_func=None):
    """Offline Consumer: Polls queue and scores events via HTTP API or In-Memory model."""
    global running, stats
    print("[CONSUMER] Scoring engine started. Polling transaction stream...")
    
    while running or not mock_stream_queue.empty():
        try:
            # Poll event
            txn_event = mock_stream_queue.get(timeout=0.5)
        except queue.Empty:
            continue
            
        # Score transaction
        result = None
        if use_api:
            # HTTP Mode
            try:
                r = requests.post(f"{API_URL}/score", json=txn_event, timeout=2)
                if r.status_code == 200:
                    result = r.json()
            except Exception as e:
                print(f"\n[ERROR] API request failed: {e}")
                running = False
                break
        else:
            # Direct In-Memory Mode (Zero-Setup Fallback)
            if api_score_func:
                try:
                    # Mock Pydantic transaction
                    from realtime_api import Transaction
                    txn_pydantic = Transaction(**txn_event)
                    result = api_score_func(txn_pydantic)
                except Exception as e:
                    print(f"\n[ERROR] In-memory scoring failed: {e}")
                    running = False
                    break
                    
        if result:
            process_scoring_result(result)
            
        mock_stream_queue.task_done()
        
    print("[CONSUMER] Scoring engine stopped.")

def process_scoring_result(res):
    """Updates global metrics and logs fraud alerts to console."""
    global stats
    
    with stats_lock:
        stats["total_processed"] += 1
        
        if res.get("is_fraud_alert", 0) == 1:
            stats["total_alerts"] += 1
            
            # Print Alert Box
            print("\n" + "!"*60)
            print(f"!!! FRAUD DETECTED - TRANSACTION ID: {res['txn_id'][:8]} !!!")
            print("!"*60)
            print(f"Details: Sender: {res['sender_id'][:8]} | Receiver: {res['receiver_id'][:8]} | Amount: Rs. {res['amount']:.2f}")
            print(f"Risk Scores: Sender Prob: {res['sender_fraud_prob']:.4f} | Receiver Prob: {res['receiver_fraud_prob']:.4f}")
            
            alerts = res.get("alerts", [])
            for alert in alerts:
                alert_type = alert.get("type", "UNKNOWN")
                alert_msg = alert.get("message", "")
                print(f"-> Alert [{alert_type}]: {alert_msg}")
                
                # Update tally
                if alert_type == "SUSPECTED_ACTIVE_MULE":
                    stats["active_mules"] += 1
                elif alert_type == "COLLUSIVE_LOOP_CASHOUT":
                    stats["loop_cashouts"] += 1
                elif alert_type == "HIGH_VALUE_EXFILTRATION":
                    stats["high_value_exfil"] += 1
            print("!"*60 + "\n")
        else:
            # Print progress tick
            sys.stdout.write(".")
            sys.stdout.flush()

def show_live_dashboard():
    """Prints a summarized status report of the streaming session."""
    with stats_lock:
        print("\n" + "="*50)
        print("          LIVE STREAMING DASHBOARD SUMMARY")
        print("="*50)
        print(f"Total Transactions Scored:   {stats['total_processed']}")
        print(f"Fraud Alerts Raised:          {stats['total_alerts']} (Alert Ratio: {stats['total_alerts']/(stats['total_processed']+1e-5)*100:.2f}%)")
        print("-"*50)
        print(f"Alert breakdown by type:")
        print(f"  - Active Mule Accounts:     {stats['active_mules']}")
        print(f"  - Collusive Loop Cashouts:  {stats['loop_cashouts']}")
        print(f"  - High Value Exfiltrations: {stats['high_value_exfil']}")
        print("="*50 + "\n")

def main():
    global running
    
    # 1. Load sample streaming data
    if not os.path.exists(RAW_TXN_PATH):
        print(f"[ERROR] Raw transactions not found at {RAW_TXN_PATH}. Run generator.py first.")
        return
        
    df_raw = pd.read_csv(RAW_TXN_PATH)
    # Sort chronologically
    df_raw = df_raw.sort_values('timestamp')
    # Filter to benign + fraud burst
    print(f"[INFO] Loaded {len(df_raw)} transactions for streaming simulation.")
    
    # Take a sample slice (e.g. 100 transactions) to demonstrate the pipeline quickly
    df_sample = df_raw.sample(n=120, random_state=42).sort_values('timestamp')
    
    # 2. Check systems and set modes
    api_online = check_api_health()
    kafka_online = check_kafka_connection()
    
    api_score_func = None
    use_api = True
    
    print("\n" + "="*50)
    print("      REAL-TIME STREAMING INGESTION PIPELINE")
    print("="*50)
    print(f"FastAPI Server at Port 8000: {'ONLINE' if api_online else 'OFFLINE'}")
    print(f"Kafka Broker at Port 9092:   {'ONLINE' if kafka_online else 'OFFLINE (Fallback to Thread Queue)'}")
    
    if not api_online:
        print("[INFO] FastAPI server is offline. Enabling IN-PROCESS in-memory scoring fallback...")
        try:
            # Add src to python path to import
            sys.path.append(os.path.abspath("src"))
            import realtime_api
            # Trigger manual startup load
            realtime_api.startup_event()
            api_score_func = realtime_api.score_transaction
            use_api = False
            print("[INFO] Successfully initialized in-process XGBoost scoring engine!")
        except Exception as e:
            print(f"[ERROR] Failed to initialize in-process scoring engine: {e}")
            return
            
    print("="*50 + "\n")
    print("Starting pipeline... Press Ctrl+C to terminate early and show summary dashboard.\n")
    
    # 3. Start Streaming Mock Threads (or Kafka if online)
    # For a deterministic and zero-setup demo, the thread queue is extremely fast and robust.
    p_thread = threading.Thread(target=producer_thread_mock, args=(df_sample, 0.15))
    c_thread = threading.Thread(target=consumer_thread_mock, args=(use_api, api_score_func))
    
    p_thread.start()
    c_thread.start()
    
    try:
        # Keep main thread alive while background workers are active
        while p_thread.is_alive() or c_thread.is_alive():
            if not p_thread.is_alive() and mock_stream_queue.empty():
                running = False
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[WARNING] KeyboardInterrupt detected. Stopping streaming threads...")
        running = False
        
    # Wait for completion
    p_thread.join()
    c_thread.join()
    
    # 4. Print final statistics report
    show_dashboard_final()

def show_dashboard_final():
    """Prints a beautiful, detailed terminal dashboard summarizing the simulation."""
    print("\n" + "="*60)
    print("           REAL-TIME FRAUD SCORING PIPELINE SHUTDOWN")
    print("="*60)
    print(f"Simulation Status:           COMPLETED SUCCESSFUL")
    print(f"Total Transactions Scored:   {stats['total_processed']}")
    print(f"Total Suspicious Flags:      {stats['total_alerts']}")
    print("-"*60)
    print("FRAUD PATTERN DETECTION SUMMARY:")
    print(f"  [MULE_LAYERING]  Active Mules Flagged:     {stats['active_mules']}")
    print(f"  [COLLUSIVE_RING] Loops Cashed-Out Alert:   {stats['loop_cashouts']}")
    print(f"  [HIGH_VALUE_TXN] Exfiltrations Flagged:    {stats['high_value_exfil']}")
    print("-"*60)
    print("ENVIRONMENT REPORT:")
    print(f"  - Database: Redis Hash Store (Offline fallback mode: mock_redis.json)")
    print(f"  - Ingestion: Confluent-Kafka stream (Offline fallback mode: Threaded Queue)")
    print(f"  - Model: Cost-Sensitive XGBoost (models/xgb_fraud_model.json)")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
