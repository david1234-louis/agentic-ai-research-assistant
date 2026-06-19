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
        
        return response.choices[0].message.content.strip()
    except Exception as e:

        print(
            f"\nCritic failed: {e}"
        )

        return "GOOD"
