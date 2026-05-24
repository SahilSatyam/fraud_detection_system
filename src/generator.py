import pandas as pd
import numpy as np
from faker import Faker
import random
import uuid
from datetime import datetime, timedelta
import os
from tqdm import tqdm

# Configuration
NUM_USERS = 1000
NUM_BENIGN_TXNS = 5000
NUM_MULE_SCENARIOS = 50
NUM_COLLUSIVE_RINGS = 20
OUTPUT_DIR = "data/raw"

fake = Faker()
Faker.seed(42)
np.random.seed(42)
random.seed(42)

def generate_users(n=1000):
    """Generates user profiles with devices."""
    print(f"Generating {n} users...")
    users = []
    for _ in range(n):
        uid = str(uuid.uuid4())
        users.append({
            "user_id": uid,
            "name": fake.name(),
            "vpa": f"{fake.user_name()}@upi",
            "phone": fake.phone_number(),
            "device_id": fake.sha256()[:16],  # Simulated device fingerprint
            "risk_flag": 0  # Default benign
        })
    return pd.DataFrame(users)

def generate_benign_transactions(users_df, n=5000):
    """Generates random, low-value peer-to-peer transactions."""
    print(f"Generating {n} benign transactions...")
    txns = []
    user_ids = users_df['user_id'].tolist()
    
    start_date = datetime.now() - timedelta(days=30)
    
    for _ in tqdm(range(n)):
        sender, receiver = random.sample(user_ids, 2)
        amount = round(random.uniform(10, 5000), 2)
        ts = start_date + timedelta(minutes=random.randint(0, 43200))
        
        txns.append({
            "txn_id": str(uuid.uuid4()),
            "sender_id": sender,
            "receiver_id": receiver,
            "amount": amount,
            "timestamp": ts,
            "type": "P2P",
            "is_fraud": 0
        })
    return txns

def inject_mule_scenarios(users_df, existing_txns):
    """
    Pattern: Many small transfers IN to one node (Mule), 
    followed by one large transfer OUT.
    """
    print(f"Injecting {NUM_MULE_SCENARIOS} mule scenarios...")
    txns = existing_txns.copy()
    user_ids = users_df['user_id'].tolist()
    
    for _ in range(NUM_MULE_SCENARIOS):
        # 1. Select a Mule Account
        mule_id = random.choice(user_ids)
        
        # 2. Select 5-10 Victim Accounts
        num_victims = random.randint(5, 10)
        victims = random.sample(user_ids, num_victims)
        
        # 3. Base time for this burst of activity
        base_time = datetime.now() - timedelta(days=random.randint(1, 20))
        
        total_stolen = 0
        
        # 4. Generate incoming small transactions (Layering)
        for v in victims:
            amount = round(random.uniform(500, 2000), 2)
            total_stolen += amount
            txns.append({
                "txn_id": str(uuid.uuid4()),
                "sender_id": v,
                "receiver_id": mule_id,  # Money IN to Mule
                "amount": amount,
                "timestamp": base_time + timedelta(seconds=random.randint(10, 300)),
                "type": "P2P",
                "is_fraud": 1,
                "pattern": "MULE_LAYERING"
            })
            
        # 5. Generate one large outgoing transaction (Cashout)
        cashout_receiver = random.choice(user_ids) # Could be a 'master' mule
        txns.append({
            "txn_id": str(uuid.uuid4()),
            "sender_id": mule_id,  # Money OUT from Mule
            "receiver_id": cashout_receiver,
            "amount": total_stolen * 0.95, # Keep 5% commission
            "timestamp": base_time + timedelta(minutes=random.randint(10, 60)),
            "type": "CASHOUT",
            "is_fraud": 1,
            "pattern": "MULE_CASHOUT"
        })
        
    return txns

def inject_collusive_rings(users_df, existing_txns):
    """
    Pattern: Circular trading A -> B -> C -> A to inflate volume.
    """
    print(f"Injecting {NUM_COLLUSIVE_RINGS} collusive rings...")
    txns = existing_txns.copy()
    user_ids = users_df['user_id'].tolist()
    
    for _ in range(NUM_COLLUSIVE_RINGS):
        # Ring size 3 to 5
        ring_size = random.randint(3, 5)
        ring_members = random.sample(user_ids, ring_size)
        
        base_time = datetime.now() - timedelta(days=random.randint(1, 10))
        amount = round(random.uniform(10000, 50000), 2)
        
        for i in range(ring_size):
            sender = ring_members[i]
            receiver = ring_members[(i + 1) % ring_size] # Wraps back to 0
            
            txns.append({
                "txn_id": str(uuid.uuid4()),
                "sender_id": sender,
                "receiver_id": receiver,
                "amount": amount,
                "timestamp": base_time + timedelta(minutes=i*10),
                "type": "CIRCULAR",
                "is_fraud": 1,
                "pattern": "COLLUSIVE_RING"
            })
            
    return txns

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. Generate Users
    df_users = generate_users(NUM_USERS)
    df_users.to_csv(f"{OUTPUT_DIR}/users.csv", index=False)
    
    # 2. Generate Base Transactions
    txns = generate_benign_transactions(df_users, NUM_BENIGN_TXNS)
    
    # 3. Inject Fraud
    txns = inject_mule_scenarios(df_users, txns)
    txns = inject_collusive_rings(df_users, txns)
    
    # 4. Save
    df_txns = pd.DataFrame(txns)
    # Sort by time for realism
    df_txns = df_txns.sort_values(by='timestamp')
    df_txns.to_csv(f"{OUTPUT_DIR}/transactions.csv", index=False)
    
    print(f"\nSUCCESS! Data generated in {OUTPUT_DIR}")
    print(f"Total Users: {len(df_users)}")
    print(f"Total Transactions: {len(df_txns)}")
    print(f"Fraud Transactions: {len(df_txns[df_txns['is_fraud']==1])}")

if __name__ == "__main__":
    main()