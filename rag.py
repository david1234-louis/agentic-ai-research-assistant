from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from dotenv import load_dotenv
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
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

def chunk_text(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    return splitter.split_text(text)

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
# Structured Retrieval
# -----------------------

def retrieve_chunks_structured(
    query,
    top_k=5
):

    query_embedding = embedding_model.encode(
        query
    ).tolist()

    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )

    chunks = []

    for match in results["matches"]:

        source = match["metadata"].get(
            "source",
            "Unknown"
        )

        chunk_id = match["metadata"].get(
            "chunk_id",
            "Unknown"
        )

        score = round(
            match["score"],
            3
        )

        chunks.append(
            {
                "source": source,
                "chunk_id": chunk_id,
                "score": score,
                "text": match["metadata"]["text"]
            }
        )

    return chunks


# -----------------------
# Format Chunks
# -----------------------

def format_chunks(chunks):

    contexts = []

    for chunk in chunks:

        contexts.append(
            f"""
===============================
SOURCE: {chunk['source']}
CHUNK: {chunk['chunk_id']}
SCORE: {chunk['score']}

{chunk['text']}
"""
        )

    return "\n\n".join(contexts)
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
        top_k=5,
        include_metadata=True
    )

    print("\nRAG RETRIEVAL RESULTS:")

    contexts = []

    for match in results["matches"]:

        source = match["metadata"].get(
            "source",
            "Unknown"
        )

        chunk_id = match["metadata"].get(
            "chunk_id",
            "Unknown"
        )

        score = round(
            match["score"],
            3
        )

        print(
            f"Source: {source} | "
            f"Chunk: {chunk_id} | "
            f"Score: {score}"
        )

        contexts.append(
            f"""
        ===============================
SOURCE: {source}
CHUNK: {chunk_id}
SCORE: {score}

{match['metadata']['text']}
"""
        )

    return "\n\n".join(contexts)