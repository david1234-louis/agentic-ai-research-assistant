from llm_client import client
from config import MODEL_NAME

def generate_report(
    query,
    results,
    feedback=""
):

    prompt = f"""
User Request:
{query}

Collected Information:
{results}

Feedback:
{feedback}

If feedback is provided, improve the report
using that feedback.

Create a structured report.

Include:

1. Summary

2. Key Findings

3. Final Answer

Make the report detailed, accurate,
and directly answer the user's request.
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

    return response.choices[0].message.content