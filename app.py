import os
import chromadb
from fastapi import FastAPI
from groq import Groq
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

app = FastAPI(title="Cockpit Manual Assistant")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="./chroma_cockpit_db")
collection = client.get_or_create_collection(name="cockpit_manual")
groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])

class AskRequest(BaseModel):
    question: str

@app.post("/ask")
def ask_manual(req: AskRequest):
    q_emb = embedder.encode([req.question], normalize_embeddings=True).tolist()
    results = collection.query(query_embeddings=q_emb, n_results=2)
    docs = results["documents"][0] if results["documents"] else []
    distances = results["distances"][0] if results["distances"] else []

    if not docs or (distances and distances[0] > 1.35):
        return {
            "answer": "Not found in the loaded vehicle manual. Please consult an authorized service center.",
            "sources": [],
        }

    context = "\n---\n".join(docs)
    completion = groq_client.chat.completions.create(
        model="openai/gpt-oss-20b",
        temperature=0.1,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer ONLY from the provided vehicle manual excerpts in 2-3 concise lines. "
                    "If the answer is missing, say you do not have that procedure."
                ),
            },
            {"role": "user", "content": f"Manual:\n{context}\n\nQuestion: {req.question}"},
        ],
    )
    return {
        "answer": completion.choices[0].message.content.strip(),
        "sources": docs,
    }
