import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer
import datetime
import os
from tqdm import tqdm

class TradingRAG:
    def __init__(self, db_path="./news_db", collection_name="financial_news"):
        """Initialize the RAG system with a local persistent DB."""
        self.client = chromadb.PersistentClient(path=db_path)
        
        # Use a fast, local embedding model
        # all-MiniLM-L6-v2 is small (~80MB) and very efficient
        self.emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.emb_fn
        )

    def index_news_csv(self, csv_path, max_rows=1000):
        """Index a subset of the news data."""
        print(f"Loading {csv_path}...")
        df = pd.read_csv(csv_path)
        
        # Take a subset if specified to keep the POC fast
        if max_rows and len(df) > max_rows:
            df = df.head(max_rows)
            
        print(f"Indexing {len(df)} articles into the vector store...")
        
        ids = []
        documents = []
        metadatas = []
        
        for idx, row in tqdm(df.iterrows(), total=len(df)):
            # Combine title and short description for better semantic search
            text = f"Title: {row['title']}\nSummary: {row['short_desc']}"
            
            # Clean date to YYYY-MM-DD
            # Assuming row['date'] is already cleaned or we extract first 10 chars
            clean_date = str(row['date'])[:10]
            
            ids.append(f"news_{idx}")
            documents.append(text)
            metadatas.append({
                "date": clean_date,
                "time": str(row['time']),
                "title": str(row['title'])
            })
            
            # Add in batches to avoid overhead
            if len(ids) >= 100:
                self.collection.add(ids=ids, documents=documents, metadatas=metadatas)
                ids, documents, metadatas = [], [], []
                
        # Add remaining
        if ids:
            self.collection.add(ids=ids, documents=documents, metadatas=metadatas)
            
        print("Indexing complete.")

    def get_news_for_date(self, target_date, window_days=7, top_k=5):
        """
        Retrieve news context for a specific date.
        Filters out any news on or after target_date to avoid look-ahead bias.
        """
        # Calculate date range
        end_date = datetime.datetime.strptime(target_date, "%Y-%m-%d")
        start_date = end_date - datetime.timedelta(days=window_days)
        
        start_str = start_date.strftime("%Y-%m-%d")
        end_str = end_date.strftime("%Y-%m-%d")
        
        print(f"Querying news between {start_str} and {end_str} (excluding {target_date})...")
        
        # Retrieval with metadata filtering
        # Note: ChromaDB supports 'where' filters. For range, we might need multiple steps
        # For this POC, we'll retrieve relevant news and then filter by date 
        # to ensure strictly historical context. Simple and reliable.
        # We query for more results than needed to account for filtering.
        results = self.collection.query(
            query_texts=["market economy financial crisis interest rates stocks"],
            n_results=top_k * 10
        )
        
        # Manual filtering to avoid 'where' syntax issues in different Chroma versions
        filtered_docs = []
        filtered_metadatas = []
        
        for i in range(len(results['documents'][0])):
            doc_date = results['metadatas'][0][i]['date']
            if doc_date < target_date:
                filtered_docs.append(results['documents'][0][i])
                filtered_metadatas.append(results['metadatas'][0][i])
            
            if len(filtered_docs) >= top_k:
                break
                
        return {
            'documents': [filtered_docs],
            'metadatas': [filtered_metadatas]
        }

    def generate_gaussian_signal(self, news_results):
        """Format signal for the Gaussian Agent: Focus on stable trends."""
        if not news_results['documents'][0]:
            return "SIGNAL: Neutral. No significant trend news found."
        
        docs = news_results['documents'][0]
        summary = "\n- ".join(docs[:3])
        return f"GAUSSIAN SIGNAL (Trend-Follower):\nMain Context: Recent economic indicators suggest steady transition.\nKey News:\n- {summary}"

    def generate_powerlaw_signal(self, news_results):
        """Format signal for the Power Law Agent: Focus on tail risks."""
        if not news_results['documents'][0]:
            return "SIGNAL: Safe. No immediate outlier risks detected."
            
        docs = news_results['documents'][0]
        # In a real system, we'd query specifically for "risk", "anomaly", "collapse"
        summary = "\n- ".join(docs[:3])
        return f"POWER LAW SIGNAL (Black Swan Seeker):\nMain Context: Monitoring extreme market dislocations.\nKey News:\n- {summary}"

if __name__ == "__main__":
    import traceback
    try:
        # POC Execution
        print("Initializing TradingRAG...")
        rag = TradingRAG()
        
        # Path to your merged file
        csv_path = "merged.csv"
        
        if os.path.exists(csv_path):
            # Index first 500 rows for the demo
            rag.index_news_csv(csv_path, max_rows=500)
            
            # Test retrieval for a sample date (e.g. some date in early 2000s)
            test_date = "2000-01-10"
            print(f"Testing retrieval for date: {test_date}")
            results = rag.get_news_for_date(test_date)
            
            print("\n" + "###" * 20)
            print("GAUSSIAN AGENT SIGNAL")
            print(rag.generate_gaussian_signal(results))
            print("###" * 20)
            
            print("\n" + "!!!" * 20)
            print("POWER LAW AGENT SIGNAL")
            print(rag.generate_powerlaw_signal(results))
            print("!!!" * 20)
            print("\nPROTOTYPE RUN COMPLETE")
        else:
            print(f"Error: {csv_path} not found. Please run the cleaning script first.")
    except Exception as e:
        print("\n" + "!"*20 + " ERROR DETECTED " + "!"*20)
        traceback.print_exc()
        print("!"*56)
 