import pandas as pd
from sentence_transformers import SentenceTransformer
import chromadb
import hashlib

df = pd.read_csv('data/filtered_complaints.csv')
print("Rows:", len(df))

# Simple chunking function
def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = ' '.join(words[start:end])
        chunks.append(chunk)
        start = start + chunk_size - overlap
    return chunks

# Chunk all narratives
all_chunks = []
all_metadatas = []
all_ids = []

for idx, row in df.iterrows():
    text = row['clean_narrative']
    chunks = chunk_text(text)
    for i, chunk in enumerate(chunks):
        chunk_id = str(idx) + '_' + str(i)
        all_chunks.append(chunk)
        all_metadatas.append({
            'complaint_id': str(row.get('Complaint ID', idx)),
            'product': str(row['Product']),
            'issue': str(row.get('Issue', '')),
            'chunk_index': i
        })
        all_ids.append(chunk_id)

print("Total chunks:", len(all_chunks))

# Embeddings
print("Loading model...")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("Creating embeddings...")
embeddings = model.encode(all_chunks, show_progress_bar=True)

# Save to ChromaDB
print("Saving to ChromaDB...")
client = chromadb.PersistentClient(path="vector_store")
collection = client.get_or_create_collection("complaints")
collection.add(ids=all_ids, embeddings=embeddings.tolist(), documents=all_chunks, metadatas=all_metadatas)
print("Saved", collection.count(), "chunks")
print("Done")
