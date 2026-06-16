from rag import (
    load_pdf,
    chunk_text,
    create_embeddings
)

from pinecone import Pinecone
from dotenv import load_dotenv

import os

# -----------------------
# Environment
# -----------------------

load_dotenv()

# -----------------------
# Pinecone
# -----------------------

pc = Pinecone(
    api_key=os.getenv("PINECONE_API_KEY")
)

index = pc.Index("agent-rag")

# -----------------------
# PDF
# -----------------------

pdf_name = "test.pdf"

# -----------------------
# Load PDF
# -----------------------

text = load_pdf(pdf_name)

# -----------------------
# Chunk Text
# -----------------------

chunks = chunk_text(
    text,
    chunk_size=500,
    overlap=100
)

print("Chunks:", len(chunks))

# -----------------------
# Create Embeddings
# -----------------------

embeddings = create_embeddings(chunks)

# -----------------------
# Create Pinecone Vectors
# -----------------------

vectors = []

for i, (chunk, embedding) in enumerate(
    zip(chunks, embeddings)
):

    vectors.append(
        {
            "id": str(i),

            "values": embedding.tolist(),

            "metadata": {
                "text": chunk,
                "source": pdf_name,
                "chunk_id": i
            }
        }
    )

# -----------------------
# Upload
# -----------------------

index.upsert(vectors)

print(
    f"Uploaded {len(vectors)} vectors"
)

# -----------------------
# Debug Chunks
# -----------------------

print("\n========== CHUNKS ==========\n")

for i, chunk in enumerate(chunks):

    print(f"\nChunk {i+1}\n")

    print(chunk[:500])

    print("\n---------------------------")