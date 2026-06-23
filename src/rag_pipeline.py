"""RAG pipeline for complaint analysis."""
import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
client = chromadb.PersistentClient(path="vector_store")
collection = client.get_collection("complaints")

PROMPT_TEMPLATE = """You are a financial analyst assistant for CrediTrust.
Use the complaint excerpts below to answer the question.
If the context does not contain enough information, say so.

Context:
{context}

Question: {question}

Answer:"""

def retrieve(query, k=5):
    """Search vector store for relevant chunks."""
    query_embedding = model.encode([query]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=k)
    return results

def generate_answer(query):
    """Full RAG pipeline: retrieve + generate."""
    results = retrieve(query)
    chunks = results['documents'][0]
    sources = results['metadatas'][0]
    
    context = "\n".join(chunks)
    prompt = PROMPT_TEMPLATE.format(context=context, question=query)
    
    # Simple extractive answer (no LLM needed for demo)
    words = context.split()
    summary = "Based on " + str(len(chunks)) + " complaints, here are the key issues found. " + " ".join(words[:100]) + "..."
    
    return summary, chunks, sources

if __name__ == "__main__":
    questions = [
        "What problems do credit card users report?",
        "Why are customers unhappy with savings accounts?",
        "What issues appear in money transfer complaints?"
    ]
    for q in questions:
        print("\nQ:", q)
        ans, chunks, sources = generate_answer(q)
        print("A:", ans[:200])
        print("Sources:", len(chunks))
    print("\nDone")
