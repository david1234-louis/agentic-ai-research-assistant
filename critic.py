from llm_client import client
from config import MODEL_NAME

def critique_answer(query, answer):

    prompt = f"""
User Question:
{query}

Answer:
{answer}

Evaluate the answer.

If improvements are needed, respond:

BAD:
<reason>

FEEDBACK:
<specific improvements>

If no improvements are needed, respond:

GOOD:
<reason>

Do not provide feedback after GOOD.
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )
    
    return response.choices[0].message.content.strip()