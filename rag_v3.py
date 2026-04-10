import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
import datetime
import os
import sys
import time 
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

# Ensure output is UTF-8 to avoid console issues
if sys.stdout.encoding != 'utf-8':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

class TradingRAG:
    def __init__(self, db_path="./news_db", collection_name="financial_news"):
        print(f"Initializing TradingRAG at {db_path}...")
        t0 = time.time()
        self.client = chromadb.PersistentClient(path=db_path)
        print(f"  ChromaDB Client initialized in {time.time() - t0:.2f}s")
        
        t1 = time.time()
        self.emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        print(f"  Embedding model loaded in {time.time() - t1:.2f}s")
        
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.emb_fn
        )
        
        print("  Initializing FinBERT model and Projection Layer...")
        t2 = time.time()
        self.finbert_tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
        self.finbert_model = AutoModel.from_pretrained("ProsusAI/finbert", use_safetensors=True)
        
        # 768d to 128d Compression Layer
        # Currently initialized with untuned weights
        self.projection = nn.Linear(768, 128)
        self.projection.eval() 
        
        print(f"  FinBERT & Compression Layer loaded in {time.time() - t2:.2f}s")

    def index_news_csv(self, csv_path, max_rows=100):
        print(f"Loading data from {csv_path}...")
        df = pd.read_csv(csv_path)
        
        if max_rows and len(df) > max_rows:
            df = df.head(max_rows)
            
        print(f"Indexing {len(df)} articles...")
        
        ids = []
        documents = []
        metadatas = []
        
        for idx, row in df.iterrows():
            title = str(row.get('title', 'No Title'))
            short_desc = str(row.get('short_desc', 'No Description'))
            text = f"Title: {title}\nSummary: {short_desc}"
            
            # Robust date handling
            raw_date = str(row.get('date', ''))
            clean_date = raw_date[:10] if len(raw_date) >= 10 else "1900-01-01"
            
            ids.append(f"news_{idx}")
            documents.append(text)
            metadatas.append({
                "date": clean_date,
                "title": title
            })
            
            if len(ids) >= 50:
                self.collection.add(ids=ids, documents=documents, metadatas=metadatas)
                print(f"  Indexed {idx+1}/{len(df)}...")
                ids, documents, metadatas = [], [], []
                
        if ids:
            self.collection.add(ids=ids, documents=documents, metadatas=metadatas)
        print("Indexing Complete.")

    def get_news_for_date(self, target_date, query="market economy financial", top_k=15):
        print(f"Retrieving news for '{query}' before {target_date}...")
        
        results = self.collection.query(
            query_texts=[query],
            n_results=min(top_k * 20, self.collection.count())
        )
        
        filtered_docs = []
        seen_titles = set()
        
        for i in range(len(results['documents'][0])):
            doc_date = results['metadatas'][0][i]['date']
            title = results['metadatas'][0][i]['title'].strip().lower()
            
            if doc_date >= target_date:
                continue
                
            if title in seen_titles:
                continue
            
            filtered_docs.append(results['documents'][0][i])
            seen_titles.add(title)
            
            if len(filtered_docs) >= top_k:
                break
                
        return filtered_docs

    def format_gaussian_signal(self, docs):
        if not docs: return "NO DATA"
        return "GAUSSIAN SIGNAL (Top 15 - Mainstream):\n- " + "\n- ".join(docs)

    def format_powerlaw_signal(self, docs):
        if not docs: return "NO DATA"
        return f"POWER LAW SIGNAL (Top 50 - Tail Risks):\n[Found {len(docs)} signals]\n- " + "\n- ".join(docs)

    def get_finbert_sentiment_128d(self, docs):
        """Generates a mean 128d sentiment vector compressed from FinBERT 768d."""
        if not docs:
            return None
            
        print(f"  Extracting FinBERT sentiment and compressing to 128d for {len(docs)} documents...")
        t0 = time.time()
        
        inputs = self.finbert_tokenizer(
            docs, 
            padding=True, 
            truncation=True, 
            return_tensors='pt', 
            max_length=512
        )
        
        with torch.no_grad():
            outputs = self.finbert_model(**inputs)
            cls_embeddings = outputs.last_hidden_state[:, 0, :] 
            mean_embedding_768d = cls_embeddings.mean(dim=0)
            
            # Compress using the linear layer
            compressed_embedding_128d = self.projection(mean_embedding_768d)
            
        print(f"  Extraction & Compress took {time.time() - t0:.2f}s")
        return compressed_embedding_128d.numpy()

if __name__ == "__main__":
    import traceback
    try:
        start_time = time.time()
        rag = TradingRAG()
        csv_path = "merged.csv"
        
        if os.path.exists(csv_path):
            current_count = rag.collection.count()
            if current_count == 0:
                print("Database is empty. Indexing 2500 rows for the demo...")
                rag.index_news_csv(csv_path, max_rows=2500)
            else:
                print(f"Database already contains {current_count} articles. Skipping indexing for speed.")
            
            test_date = "2000-01-10"
            
            # 1. Gaussian Retrieval
            print("\n--- Generating Gaussian Signal ---")
            t_g0 = time.time()
            g_docs = rag.get_news_for_date(test_date, query="market economy finance", top_k=15)
            print(f"  Gaussian Retrieval took {time.time() - t_g0:.2f}s")
            
            # 2. Power Law Retrieval
            print("\n--- Generating Power Law Signal ---")
            t_p0 = time.time()
            p_docs = rag.get_news_for_date(test_date, query="financial risk crash anomaly debt", top_k=50)
            print(f"  Power Law Retrieval took {time.time() - t_p0:.2f}s")
            
            # 3. FinBERT Sentiment Generation (Compressed to 128d)
            print("\n--- Generating FinBERT 128d Sentiment ---")
            finbert_sentiment_128d = rag.get_finbert_sentiment_128d(g_docs)
            
            print("\n" + "="*60)
            print(rag.format_gaussian_signal(g_docs))
            print("-" * 30)
            print(rag.format_powerlaw_signal(p_docs))
            print("-" * 30)
            if finbert_sentiment_128d is not None:
                print(f"FINBERT 128d VECTOR: Shape {finbert_sentiment_128d.shape}")
                print(f"Values : {finbert_sentiment_128d}")
            else:
                print("FINBERT SENTIMENT: NO DATA")
            print("="*60)
            print("\nSUCCESS: Differentiated RAG signals generated.")
            end_time = time.time()
            print(f"\nTotal Execution Time: {end_time - start_time:.2f} seconds")
        else:
            print("ERROR: merged.csv not found.")
            
    except Exception:
        print("\nCRITICAL ERROR:")
        traceback.print_exc()
        sys.exit(1)
