from llm_client import client
from config import MODEL_NAME


def extract_fact(user_query):

    prompt = f"""
Extract a long-term user fact.

Examples:

User: My name is David
Fact: User's name is David

User: I like Medical Imaging
Fact: User likes Medical Imaging

User: My favorite AI field is Computer Vision
Fact: User is interested in Computer Vision

User: Hello
Fact: NONE

User:
{user_query}

Return ONLY the fact.

Return NONE if there is no useful long-term fact.
"""
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )
        print("\nFACT EXTRACTOR RAW OUTPUT:")
        print(response.choices[0].message.content)

        return response.choices[0].message.content.strip()
        
    except Exception as e:

        print(
            f"\nFact extraction failed: {e}"
        )
        return "NONE"
    