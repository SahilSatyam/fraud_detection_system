import os
import pandas as pd
import networkx as nx
from neo4j import GraphDatabase
from dotenv import load_dotenv
from networkx.algorithms.community import greedy_modularity_communities

load_dotenv()

# Configuration
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password123")

class GraphAnalytics:
    def __init__(self):
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    def close(self):
        self.driver.close()

    def load_graph_to_networkx(self):
        """
        Fetches the graph from Neo4j.
        Filter: We only fetch transactions > 5000 to isolate high-value laundering rings
        from the noise of small daily payments.
        """
        print("📥 Fetching HIGH VALUE graph data (> 5000)...")
        query = """
        MATCH (s:User)-[r:TRANSACTED_WITH]->(t:User)
        WHERE r.amount > 5000
        RETURN s.id as source, t.id as target, r.amount as weight
        """
        with self.driver.session() as session:
            results = session.run(query)
            G = nx.DiGraph()
            for record in results:
                G.add_edge(record['source'], record['target'], weight=record['weight'])
            
            print(f"📊 High-Value Subgraph Loaded: {G.number_of_nodes()} Nodes, {G.number_of_edges()} Edges")
            return G

    def run_algorithms(self, G):
        """Runs PageRank and Community Detection."""
        print("🧠 Running Graph Algorithms...")
        
        # 1. PageRank (Measure of influence/centrality)
        print("   -> Calculating PageRank...")
        pagerank = nx.pagerank(G, weight='weight')
        
        # 2. Community Detection (Greedy Modularity)
        # Finds dense clusters (potential rings)
        print("   -> Detecting Communities (Fraud Rings)...")
        # Convert to undirected for community detection usually works better for finding clusters
        G_undirected = G.to_undirected()
        communities = greedy_modularity_communities(G_undirected)
        
        # Map community ID to user
        community_map = {}
        for i, community in enumerate(communities):
            for user_id in community:
                community_map[user_id] = i
                
        return pagerank, community_map

    def write_features_to_neo4j(self, pagerank, community_map):
        """Writes the calculated features back to Neo4j nodes."""
        print("💾 Saving Graph Features back to Neo4j...")
        
        query = """
        UNWIND $batch as row
        MATCH (u:User {id: row.user_id})
        SET u.pagerank = row.pagerank,
            u.community_id = row.community_id
        """
        
        batch_data = []
        for user_id, pr in pagerank.items():
            comm_id = community_map.get(user_id, -1)
            batch_data.append({
                "user_id": user_id,
                "pagerank": float(pr),
                "community_id": int(comm_id)
            })
            
        # Write in batches
        with self.driver.session() as session:
            batch_size = 1000
            for i in range(0, len(batch_data), batch_size):
                batch = batch_data[i:i+batch_size]
                session.run(query, batch=batch)

    def detect_collusive_rings(self, community_map, G):
        """
        NEW LOGIC: Uses Strongly Connected Components (SCCs).
        A 'Ring' is a group where money flows in a closed loop (A->B->C->A).
        """
        print("\n🕵️  ANALYZING FOR CYCLES (SCCs)...")
        
        # Get all Strongly Connected Components
        # (Subgraphs where every node is reachable from every other node)
        sccs = list(nx.strongly_connected_components(G))
        
        suspicious_rings = 0
        
        for component in sccs:
            size = len(component)
            
            # Filter: We only care about small loops (3 to 8 people)
            # Size 1 is just a person, Size 2 is usually just a refund.
            if 3 <= size <= 8:
                suspicious_rings += 1
                
                # Calculate amount trapped in the ring (Optional advanced metric)
                subgraph = G.subgraph(component)
                total_volume = subgraph.size(weight='weight')
                
                print(f"   ⚠️  Alert: Money Loop Detected! Size: {size} Users | Vol: ₹{total_volume:.2f}")
                # print(f"      IDs: {component}")
                
                # Mark these users specifically in the community map as high risk
                # (This ensures they get a high risk score later)
                for user_id in component:
                    community_map[user_id] = 9999  # Special flag for Ring Members
        
        print(f"\n✅ Total Money Loops Detected: {suspicious_rings}")

def main():
    analytics = GraphAnalytics()
    try:
        # 1. Load
        G = analytics.load_graph_to_networkx()
        
        # 2. Analyze
        pagerank, communities = analytics.run_algorithms(G)
        
        # 3. Detect Rings (Console Output)
        analytics.detect_collusive_rings(communities, G)
        
        # 4. Enrich Neo4j
        analytics.write_features_to_neo4j(pagerank, communities)
        
    finally:
        analytics.close()

if __name__ == "__main__":
    main()