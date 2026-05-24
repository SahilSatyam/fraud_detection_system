import os
import pandas as pd
from neo4j import GraphDatabase
from dotenv import load_dotenv
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

load_dotenv()

# Configuration
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password123")

class RulesEngine:
    def __init__(self):
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    def close(self):
        self.driver.close()

    def get_ground_truth(self):
        """
        Identify actual fraudsters from the data to act as the 'Answer Key'.
        We define a 'Fraud User' as anyone involved in a fraud transaction 
        as a Receiver (Mule) or Sender (Collusive/Cashout).
        """
        query = """
        MATCH (u:User)-[r:TRANSACTED_WITH]->()
        WHERE r.is_fraud = 1
        RETURN DISTINCT u.id as user_id
        UNION
        MATCH ()-[r:TRANSACTED_WITH]->(u:User)
        WHERE r.is_fraud = 1
        RETURN DISTINCT u.id as user_id
        """
        with self.driver.session() as session:
            result = session.run(query)
            return {record["user_id"] for record in result}

    def run_velocity_rule(self, threshold=5):
        """
        Rule 1: High Fan-In.
        Flag users who received money from > 'threshold' unique people.
        """
        print(f"   🔎 Running Velocity Rule (Unique Inbound > {threshold})...")
        query = """
        MATCH (sender:User)-[:TRANSACTED_WITH]->(receiver:User)
        WITH receiver, count(DISTINCT sender) as unique_senders
        WHERE unique_senders > $threshold
        RETURN receiver.id as user_id
        """
        with self.driver.session() as session:
            result = session.run(query, threshold=threshold)
            return {record["user_id"] for record in result}

    def run_flow_through_rule(self, variance=0.10):
        """
        Rule 2: Pass-Through / Mule Account.
        Flag users where (Total Out) is within 10% of (Total In).
        This indicates the user is just moving money, not keeping it.
        """
        print(f"   🔎 Running Flow-Through Rule (In approx. Out)...")
        query = """
        MATCH (u:User)
        OPTIONAL MATCH (other)-[in_txn:TRANSACTED_WITH]->(u)
        WITH u, sum(in_txn.amount) as total_in
        OPTIONAL MATCH (u)-[out_txn:TRANSACTED_WITH]->(target)
        WITH u, total_in, sum(out_txn.amount) as total_out
        
        WHERE total_in > 1000  // Ignore small trivial accounts
          AND total_out > 0
          AND abs(total_in - total_out) / total_in <= $variance
        
        RETURN u.id as user_id
        """
        with self.driver.session() as session:
            result = session.run(query, variance=variance)
            return {record["user_id"] for record in result}

    def evaluate(self, flagged_users, true_fraud_users, total_population):
        """Calculates Precision/Recall."""
        y_true = []
        y_pred = []
        
        # We need a list of ALL users to build the classification vector
        all_users_query = "MATCH (u:User) RETURN u.id as uid"
        with self.driver.session() as session:
            all_users = [r["uid"] for r in session.run(all_users_query)]

        for uid in all_users:
            y_true.append(1 if uid in true_fraud_users else 0)
            y_pred.append(1 if uid in flagged_users else 0)

        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        print("\n📊 --- PHASE 1 EVALUATION REPORT ---")
        print(f"Total Users: {len(all_users)}")
        print(f"True Fraudsters (Ground Truth): {sum(y_true)}")
        print(f"Flagged by Rules: {sum(y_pred)}")
        print("-" * 30)
        print(f"Precision: {prec:.2f} (How many flagged were actually bad?)")
        print(f"Recall:    {rec:.2f} (How many bad guys did we catch?)")
        print(f"F1 Score:  {f1:.2f}")
        print("-" * 30)
        
        if prec < 0.5:
            print("⚠️ Insight: Low Precision means we are bothering too many innocent users.")
        if rec < 0.5:
            print("⚠️ Insight: Low Recall means sophisticated mules are escaping our simple rules.")

def main():
    engine = RulesEngine()
    
    try:
        # 1. Get the Answer Key
        true_fraudsters = engine.get_ground_truth()
        print(f"Loaded {len(true_fraudsters)} confirmed fraud accounts from ground truth.")
        
        # 2. Run Rules
        velocity_flags = engine.run_velocity_rule(threshold=4)
        flow_flags = engine.run_flow_through_rule(variance=0.15)
        
        # 3. Combine Flags (Union)
        all_flagged = velocity_flags.union(flow_flags)
        
        # 4. Evaluate
        engine.evaluate(all_flagged, true_fraudsters, 1000)
        
    finally:
        engine.close()

if __name__ == "__main__":
    main()