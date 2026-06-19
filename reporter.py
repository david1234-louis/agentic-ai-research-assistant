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

Rules:

1. Use ONLY information present in Collected Information.
2. Do NOT invent organizations, companies, institutes, or facts.
3. If information is missing, explicitly say it was not found.
4. When a source URL is available, include it.
5. Cite supporting sources for major claims.
6. Do not use outside knowledge.
7. Do not hallucinate.

Create a structured report.

Include:

# Summary

# Key Findings

For each finding include:
- Finding
- Evidence
- Source

# Final Answer

Directly answer the user's request using only the collected information.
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

        return response.choices[0].message.content
    
    except Exception as e:

        print(
            f"\nReport generation failed: {e}"
        )

        return (
            "Unable to generate report."
        )