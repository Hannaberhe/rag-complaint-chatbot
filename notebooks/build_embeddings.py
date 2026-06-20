import pandas as pd
from sentence_transformers import SentenceTransformer
import chromadb

df = pd.read_csv('data/filtered_complaints.csv')
print("Loading model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

print("Creating embeddings for", len(df), "complaints...")
texts = df['clean_narrative'].tolist()
embeddings = model.encode(texts, show_progress_bar=True)
print("Done. Shape:", embeddings.shape)

print("Saving to ChromaDB...")
client = chromadb.PersistentClient(path="vector_store")
collection = client.get_or_create_collection("complaints")

ids = [str(i) for i in range(len(df))]
metadatas = [{'product': str(row['Product']), 'issue': str(row.get('Issue', ''))} for _, row in df.iterrows()]

collection.add(ids=ids, embeddings=embeddings.tolist(), documents=texts, metadatas=metadatas)
print("Saved", collection.count(), "documents")
print("Done")
