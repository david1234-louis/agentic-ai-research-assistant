from llm_client import client
from config import MODEL_NAME

def create_plan(query):

    prompt = f"""
You are an AI planning agent.

Available tools:

1. search
- web search
- current information
- research

2. sql
- employees database
- salaries
- departments
- company data

3. rag
- PDF knowledge base
- uploaded documents

4. calculator
- math
- percentages
- averages
- comparisons

Create a step-by-step plan.

When appropriate, explicitly mention
which tool should be used.

Example:

Question:
Compare employee salaries with AI salaries

Plan:

1. Use SQL to retrieve employee salaries.
2. Use Search to find AI salary data.
3. Use Calculator to compare salaries.
4. Summarize findings.

User Request:
{query}

Return only the plan.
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