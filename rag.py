from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from dotenv import load_dotenv
import os

# -----------------------
# Load Environment
# -----------------------

load_dotenv()

# -----------------------
# Embedding Model
# -----------------------

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# -----------------------
# Pinecone
# -----------------------

pc = Pinecone(
    api_key=os.getenv("PINECONE_API_KEY")
)

index = pc.Index("agent-rag")

# -----------------------
# Load PDF
# -----------------------

def load_pdf(pdf_path):

    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text

# -----------------------
# Chunk Text
# -----------------------

def chunk_text(text, chunk_size=500, overlap=100):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunks.append(
            text[start:end]
        )

        start += chunk_size - overlap

    return chunks

# -----------------------
# Create Embeddings
# -----------------------

def create_embeddings(chunks):

    embeddings = embedding_model.encode(
        chunks,
        show_progress_bar=True
    )

    return embeddings

# -----------------------
# Retrieve Chunks
# -----------------------

def retrieve_chunks(query):

    print("\nRetrieving from Pinecone...")

    query_embedding = embedding_model.encode(
        query
    ).tolist()

    results = index.query(
        vector=query_embedding,
        top_k=3,
        include_metadata=True
    )

    contexts = []

    for i, match in enumerate(
        results["matches"],
        start=1
    ):

        contexts.append(
            f"[Chunk {i}]\n{match['metadata']['text']}"
        )

    return "\n\n".join(contexts)