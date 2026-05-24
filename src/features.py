import os
import pandas as pd
import numpy as np
import networkx as nx
from neo4j import GraphDatabase
from dotenv import load_dotenv

load_dotenv()

# Configuration
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password123")

RAW_DATA_DIR = "data/raw"
PROCESSED_DATA_DIR = "data/processed"
FEATURES_OUTPUT_PATH = f"{PROCESSED_DATA_DIR}/features.csv"

def get_neo4j_driver():
    """Attempts to connect to Neo4j database."""
    try:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        driver.verify_connectivity()
        return driver
    except Exception as e:
        print(f"[WARNING] Neo4j connection failed: {e}")
        return None

def extract_features_from_neo4j(driver):
    """
    Extracts features directly from Neo4j using Cypher.
    Matches our planned feature schema.
    """
    print("[INFO] Extracting graph and behavioral features from Neo4j...")
    
    # Query to fetch all users and their features
    query = """
    MATCH (u:User)
    
    // Inbound (Unique Senders & Total Inflow)
    OPTIONAL MATCH (sender:User)-[r_in:TRANSACTED_WITH]->(u)
    WITH u, 
         count(DISTINCT sender) as unique_senders, 
         sum(r_in.amount) as total_in,
         max(r_in.amount) as max_in
         
    // Outbound (Unique Receivers & Total Outflow)
    OPTIONAL MATCH (u)-[r_out:TRANSACTED_WITH]->(receiver:User)
    WITH u, unique_senders, total_in, max_in,
         count(DISTINCT receiver) as unique_receivers, 
         sum(r_out.amount) as total_out,
         max(r_out.amount) as max_out
         
    // Device Sharing Count
    OPTIONAL MATCH (u)-[:USES_DEVICE]->(d:Device)<-[:USES_DEVICE]-(other:User)
    WITH u, unique_senders, total_in, max_in, unique_receivers, total_out, max_out,
         count(DISTINCT other) as device_sharing_count
         
    // Check if involved in any fraudulent transactions (Ground Truth)
    OPTIONAL MATCH (u)-[f_out:TRANSACTED_WITH]->() WHERE f_out.is_fraud = 1
    WITH u, unique_senders, total_in, max_in, unique_receivers, total_out, max_out, device_sharing_count,
         count(f_out) as fraud_out_count
    OPTIONAL MATCH ()-[f_in:TRANSACTED_WITH]->(u) WHERE f_in.is_fraud = 1
    WITH u, unique_senders, total_in, max_in, unique_receivers, total_out, max_out, device_sharing_count, fraud_out_count,
         count(f_in) as fraud_in_count
         
    RETURN u.id as user_id,
           u.name as name,
           coalesce(u.pagerank, 0.0) as pagerank,
           coalesce(u.community_id, -1) as community_id,
           toInteger(unique_senders) as unique_senders,
           toFloat(total_in) as total_in,
           coalesce(toFloat(max_in), 0.0) as max_in,
           toInteger(unique_receivers) as unique_receivers,
           toFloat(total_out) as total_out,
           coalesce(toFloat(max_out), 0.0) as max_out,
           toInteger(device_sharing_count) as device_sharing_count,
           case when (fraud_out_count > 0 or fraud_in_count > 0) then 1 else 0 end as is_fraud
    """
    
    with driver.session() as session:
        result = session.run(query)
        df = pd.DataFrame([dict(r) for r in result])
        
    if df.empty:
        raise ValueError("No user nodes or features found in Neo4j.")
        
    return df

def extract_features_locally():
    """
    Fallback Mode: Extracts graph & behavioral features in-memory 
    using pandas and NetworkX from local CSV files.
    Ensures the pipeline is robust even if Neo4j is offline.
    """
    print("[INFO] Running in LOCAL OFFLINE mode using NetworkX & Pandas...")
    
    users_path = f"{RAW_DATA_DIR}/users.csv"
    txns_path = f"{RAW_DATA_DIR}/transactions.csv"
    
    if not os.path.exists(users_path) or not os.path.exists(txns_path):
        raise FileNotFoundError(f"Missing raw data. Please run generator.py first to create files in {RAW_DATA_DIR}.")
        
    users_df = pd.read_csv(users_path)
    txns_df = pd.read_csv(txns_path)
    
    print(f"[INFO] Loaded {len(users_df)} users and {len(txns_df)} transactions from local CSVs.")
    
    # 1. Transactional & Aggregation Features
    # Inflow metrics
    inflow = txns_df.groupby('receiver_id').agg(
        total_in=('amount', 'sum'),
        unique_senders=('sender_id', 'nunique'),
        max_in=('amount', 'max')
    ).reset_index().rename(columns={'receiver_id': 'user_id'})
    
    # Outflow metrics
    outflow = txns_df.groupby('sender_id').agg(
        total_out=('amount', 'sum'),
        unique_receivers=('receiver_id', 'nunique'),
        max_out=('amount', 'max')
    ).reset_index().rename(columns={'sender_id': 'user_id'})
    
    # Merge aggregations into users dataframe
    features_df = users_df.merge(inflow, on='user_id', how='left')
    features_df = features_df.merge(outflow, on='user_id', how='left')
    
    # Fill NAs for users with no transactions
    fill_cols = ['total_in', 'unique_senders', 'max_in', 'total_out', 'unique_receivers', 'max_out']
    features_df[fill_cols] = features_df[fill_cols].fillna(0)
    
    # 2. Device Sharing Count
    device_counts = users_df.groupby('device_id')['user_id'].transform('count')
    # Subtract 1 to get "sharing with OTHER users" (device_sharing_count)
    features_df['device_sharing_count'] = device_counts - 1
    
    # 3. NetworkX Graph Analytics (PageRank, SCC loops)
    print("[INFO] Constructing in-memory NetworkX directed graph for high-value transactions (> 5000)...")
    
    # Create directed graph using high-value transactions
    hv_txns = txns_df[txns_df['amount'] > 5000]
    G = nx.DiGraph()
    for _, row in hv_txns.iterrows():
        # Add edge with weight
        G.add_edge(row['sender_id'], row['receiver_id'], weight=row['amount'])
        
    print(f"[INFO] High-Value Subgraph: {G.number_of_nodes()} Nodes, {G.number_of_edges()} Edges")
    
    # PageRank
    print("[INFO] Calculating PageRank in NetworkX...")
    if len(G) > 0:
        pagerank_dict = nx.pagerank(G, weight='weight')
    else:
        pagerank_dict = {}
        
    features_df['pagerank'] = features_df['user_id'].map(pagerank_dict).fillna(0.0)
    
    # Cycle Analysis (Strongly Connected Components - SCCs)
    print("[INFO] Detecting Money Loops (Strongly Connected Components) of size 3-8...")
    sccs = list(nx.strongly_connected_components(G))
    special_ring_users = set()
    community_map = {}
    
    for i, component in enumerate(sccs):
        size = len(component)
        if 3 <= size <= 8:
            print(f"[WARNING] Loop Detected! Size: {size}")
            for uid in component:
                special_ring_users.add(uid)
                community_map[uid] = 9999  # Matches special community ID for ring members in graph_analytics.py
        else:
            for uid in component:
                community_map[uid] = i
                
    features_df['community_id'] = features_df['user_id'].map(community_map).fillna(-1).astype(int)
    features_df['in_money_loop'] = features_df['user_id'].apply(lambda x: 1 if x in special_ring_users else 0)
    
    # 4. Ground Truth Labeling
    print("[INFO] Extracting ground truth labels...")
    fraud_senders = set(txns_df[txns_df['is_fraud'] == 1]['sender_id'])
    fraud_receivers = set(txns_df[txns_df['is_fraud'] == 1]['receiver_id'])
    fraud_users = fraud_senders.union(fraud_receivers)
    
    features_df['is_fraud'] = features_df['user_id'].apply(lambda x: 1 if x in fraud_users else 0)
    
    return features_df

def process_features(df):
    """
    Performs additional feature engineering calculations 
    and handles missing/infinite values.
    """
    print("[INFO] Performing final feature engineering & cleaning...")
    
    # Pass-Through / Flow-through Ratio
    # Outflow divided by Inflow. High pass-through is characteristic of money mules.
    # We add 1e-5 to avoid division by zero.
    df['pass_through_ratio'] = df['total_out'] / (df['total_in'] + 1e-5)
    
    # Net Balance Difference
    df['net_balance_diff'] = df['total_in'] - df['total_out']
    
    # Flag high value pass-throughs
    df['is_potential_mule'] = ((df['pass_through_ratio'] >= 0.8) & (df['pass_through_ratio'] <= 1.2) & (df['total_in'] > 1000)).astype(int)
    
    # Keep only features relevant to the ML model
    cols_to_keep = [
        'user_id', 'name', 'pagerank', 'community_id',
        'unique_senders', 'total_in', 'max_in',
        'unique_receivers', 'total_out', 'max_out',
        'device_sharing_count', 'pass_through_ratio',
        'net_balance_diff', 'is_potential_mule', 
        'is_fraud'
    ]
    
    # In NetworkX mode, we also have 'in_money_loop', let's include it if present
    if 'in_money_loop' in df.columns:
        cols_to_keep.append('in_money_loop')
    else:
        # Default to 0 if Neo4j mode and not computed/saved yet
        df['in_money_loop'] = (df['community_id'] == 9999).astype(int)
        cols_to_keep.append('in_money_loop')
        
    df_clean = df[cols_to_keep].copy()
    
    # Clip any extreme outliers in ratios and scale
    df_clean['pass_through_ratio'] = df_clean['pass_through_ratio'].clip(0, 100.0)
    
    return df_clean

def main():
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    
    # Try Neo4j first, fall back to offline local mode
    driver = get_neo4j_driver()
    
    if driver is not None:
        try:
            df = extract_features_from_neo4j(driver)
            driver.close()
        except Exception as e:
            print(f"[WARNING] Neo4j feature extraction failed: {e}. Falling back to offline local processing.")
            df = extract_features_locally()
    else:
        df = extract_features_locally()
        
    # Process features
    features_df = process_features(df)
    
    # Save features
    features_df.to_csv(FEATURES_OUTPUT_PATH, index=False)
    
    print(f"\n[SUCCESS] Feature matrix saved to: {FEATURES_OUTPUT_PATH}")
    print(f"Dimensions: {features_df.shape}")
    print(f"Total population: {len(features_df)}")
    print(f"Fraud target distribution: {features_df['is_fraud'].value_counts().to_dict()}")
    print(f"Fraud ratio: {features_df['is_fraud'].mean()*100:.2f}%")

if __name__ == "__main__":
    main()
