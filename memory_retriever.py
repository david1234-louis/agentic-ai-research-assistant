from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from dotenv import load_dotenv
import os

load_dotenv()

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

pc = Pinecone(
    api_key=os.getenv("PINECONE_API_KEY")
)

index = pc.Index("agent-memory")


def save_memory_to_pinecone(
    user_query,
    assistant_answer
):

    memory_ignore = [
    "what ai field am i interested in",
    "what ai field am i interested in ?",
    "what is my favourite subject",
    "what is my favorite subject",
    "what do you know about me",
    "what do you know about me?",
    "hello",
    "hi",
    "hey",
    "thanks",
    "thank you"
]

    if user_query.lower().strip() in memory_ignore:
        return

    text = user_query 

    embedding = embedding_model.encode(
        text
    ).tolist()

    memory_id = str(
        abs(hash(text))
    )

    index.upsert(
        [
            {
                "id": memory_id,
                "values": embedding,
                "metadata": {
                    "text": text
                }
            }
        ]
    )


def retrieve_memories(query):

    query_embedding = embedding_model.encode(
        query
    ).tolist()

    results = index.query(
        vector=query_embedding,
        top_k=3,
        include_metadata=True
    )

    memories = []

    for match in results["matches"]:

        memories.append(
            match["metadata"]["text"]
        )

    return "\n\n".join(memories)