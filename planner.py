from llm_client import client
from config import MODEL_NAME

def create_plan(query):

    prompt = f"""
You are an AI planning agent.

Available tools:

1. search
- web search
- current information

2. sql
- employees database
- salaries
- departments

3. rag
- PDF knowledge base
Use rag ONLY when the user is asking about information
contained in uploaded documents.

Never use rag for general web research.

4. calculator
- math and calculations

Rules:

- Use ONLY these tools:
  search
  sql
  rag
  calculator

- Every step must contain:
  tool
  query

- Return a JSON list.

Example:

[
  {{
    "tool": "search",
    "query": "Find AI internships in India"
  }},
  {{
    "tool": "search",
    "query": "Find skills required for AI internships"
  }}
]

User Request:
{query}

Return ONLY valid JSON.
No markdown.
No explanations.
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
          f"\nPlanner failed: {e}"
      )

      return "[]"