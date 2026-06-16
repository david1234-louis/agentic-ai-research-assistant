from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from dotenv import load_dotenv

import os

load_dotenv()

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

pc = Pinecone(
    api_key=os.getenv("PINECONE_API_KEY")
)

index = pc.Index("agent-rag")

query = "What is federated learning?"

query_embedding = model.encode(
    query
).tolist()

results = index.query(
    vector=query_embedding,
    top_k=3,
    include_metadata=True
)
for match in results["matches"]:

    print("\n================")

    print(match["metadata"]["text"])