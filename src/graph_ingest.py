import os
import pandas as pd
from neo4j import GraphDatabase
from dotenv import load_dotenv
import time
from tqdm import tqdm

# Load environment variables
load_dotenv()

# Configuration
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password123") # Default dev password

DATA_DIR = "data/raw"
BATCH_SIZE = 1000

class GraphIngestor:
    def __init__(self):
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    
    def close(self):
        self.driver.close()

    def create_constraints(self):
        """Creates indexes for faster lookup."""
        print("Creating constraints...")
        query = "CREATE CONSTRAINT user_id_unique IF NOT EXISTS FOR (u:User) REQUIRE u.id IS UNIQUE"
        with self.driver.session() as session:
            session.run(query)
            # Index for devices to find mule rings sharing devices
            session.run("CREATE INDEX device_id_index IF NOT EXISTS FOR (d:Device) ON (d.id)")

    def ingest_users(self, file_path):
        """Loads users and their devices."""
        print(f"Loading Users from {file_path}...")
        df = pd.read_csv(file_path)
        
        query = """
        UNWIND $batch AS row
        MERGE (u:User {id: row.user_id})
        SET u.name = row.name, 
            u.vpa = row.vpa, 
            u.phone = row.phone,
            u.risk_flag = toInteger(row.risk_flag)
        
        MERGE (d:Device {id: row.device_id})
        MERGE (u)-[:USES_DEVICE]->(d)
        """
        
        self._batch_execute(query, df)

    def ingest_transactions(self, file_path):
        """Loads transactions as relationships."""
        print(f"Loading Transactions from {file_path}...")
        df = pd.read_csv(file_path)
        
        # FIX: The replace() function in Cypher handles the space-to-T conversion
        query = """
        UNWIND $batch AS row
        MATCH (source:User {id: row.sender_id})
        MATCH (target:User {id: row.receiver_id})
        CREATE (source)-[r:TRANSACTED_WITH {
            amount: toFloat(row.amount),
            ts: datetime(replace(row.timestamp, ' ', 'T')), 
            type: row.type,
            txn_id: row.txn_id,
            is_fraud: toInteger(row.is_fraud)
        }]->(target)
        """
        
        self._batch_execute(query, df)

    def _batch_execute(self, query, df):
        total = len(df)
        with self.driver.session() as session:
            for i in tqdm(range(0, total, BATCH_SIZE)):
                batch = df.iloc[i:i+BATCH_SIZE].to_dict('records')
                session.run(query, batch=batch)

def main():
    # 1. Check if files exist
    if not os.path.exists(f"{DATA_DIR}/users.csv"):
        print("❌ Data not found! Run generator.py first.")
        return

    ingestor = GraphIngestor()
    
    try:
        # 2. Setup Schema
        ingestor.create_constraints()
        
        # 3. Ingest Nodes (Users + Devices)
        ingestor.ingest_users(f"{DATA_DIR}/users.csv")
        
        # 4. Ingest Edges (Transactions)
        ingestor.ingest_transactions(f"{DATA_DIR}/transactions.csv")
        
        print("\n✅ Ingestion Complete. Data is live in Neo4j.")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Tip: Check your .env file for correct NEO4J_PASSWORD")
    finally:
        ingestor.close()

if __name__ == "__main__":
    main()