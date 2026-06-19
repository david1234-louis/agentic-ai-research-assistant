from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from dotenv import load_dotenv
import os
import hashlib
load_dotenv()

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

pc = Pinecone(
    api_key=os.getenv("PINECONE_API_KEY")
)

index = pc.Index("agent-memory")
MEMORY_SCORE_THRESHOLD = 0.30
def is_interest_fact(text):

    return (
        text.startswith(
            "User is interested in"
        )
    )
def save_memory_to_pinecone(
    user_query,
    assistant_answer
):

    memory_ignore = [
        "hello",
        "hi",
        "hey",
        "thanks",
        "thank you"
    ]

    if user_query.lower().strip() in memory_ignore:
        return

    # Save the answer, not the question
    text = assistant_answer.strip()
    if is_interest_fact(text):
        old_memories = retrieve_memories(
            "What AI field am I interested in?"
        )

        if text in old_memories:

            print(
                "\nInterest already exists."
            )

            return

        if (
            old_memories != "No relevant memories."
            and "User is interested in" in old_memories
        ):

            print(
                "\nPotential conflict detected:"
            )

            print(old_memories)
            
    embedding = embedding_model.encode(
        text
    ).tolist()

    memory_id = hashlib.sha256(
        text.encode()
    ).hexdigest()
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
        top_k=5,
        include_metadata=True
    )

    print("\nRAW PINECONE RESULTS:")

    for match in results["matches"]:
        print(
            "Score:",
            match["score"],
            "| Text:",
            match["metadata"]["text"]
        )

    memories = []
    seen = set()

    for match in results["matches"]:

        if match["score"] < MEMORY_SCORE_THRESHOLD:
            continue

        text = match["metadata"]["text"]

        normalized = text.lower().strip()

        if normalized not in seen:

            memories.append(text)

            seen.add(normalized)

    if not memories:

        return "No relevant memories."

    return "\n\n".join(memories)