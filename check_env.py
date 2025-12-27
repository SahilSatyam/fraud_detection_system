import sys
from neo4j import GraphDatabase
import redis
from confluent_kafka import Producer

def check_neo4j():
    try:
        # Auth matches docker-compose environment variables
        driver = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", "password123"))
        driver.verify_connectivity()
        print("✅ Neo4j Connection: SUCCESS")
        driver.close()
    except Exception as e:
        print(f"❌ Neo4j Connection: FAILED - {e}")

def check_redis():
    try:
        r = redis.Redis(host='localhost', port=6379, db=0)
        r.ping()
        print("✅ Redis Connection: SUCCESS")
    except Exception as e:
        print(f"❌ Redis Connection: FAILED - {e}")

def check_kafka():
    try:
        p = Producer({'bootstrap.servers': 'localhost:9092'})
        cluster_meta = p.list_topics(timeout=5)
        if cluster_meta.brokers:
            print(f"✅ Kafka Connection: SUCCESS (Brokers: {cluster_meta.brokers})")
        else:
            print("❌ Kafka Connection: FAILED - No brokers found")
    except Exception as e:
        print(f"❌ Kafka Connection: FAILED - {e}")

if __name__ == "__main__":
    print("--- Environment System Check ---")
    check_neo4j()
    check_redis()
    check_kafka()
    print("--------------------------------")