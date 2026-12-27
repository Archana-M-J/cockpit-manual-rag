from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

manual_text = Path("data/manual.txt").read_text(encoding="utf-8")
chunks = [block.strip() for block in manual_text.split("\n\n") if block.strip()]

embedder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embedder.encode(chunks, normalize_embeddings=True).tolist()

client = chromadb.PersistentClient(path="./chroma_cockpit_db")
collection = client.get_or_create_collection(name="cockpit_manual")

ids = [f"manual_{i}" for i in range(len(chunks))]
collection.upsert(ids=ids, documents=chunks, embeddings=embeddings)
print(f"Indexed {len(chunks)} manual sections.")
