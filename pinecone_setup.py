from pinecone import Pinecone
from dotenv import load_dotenv
import os
from pinecone import ServerlessSpec

load_dotenv()

pc = Pinecone(
    api_key=os.getenv("PINECONE_API_KEY")
)

print(pc.list_indexes())


if "agent-rag" not in [
    index["name"]
    for index in pc.list_indexes()
]:
    
    pc.create_index(
        name="agent-rag",
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )
index = pc.Index("agent-rag")