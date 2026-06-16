from llm_client import client
from config import MODEL_NAME

def choose_tool_for_step(step):

    prompt = f"""
You are selecting a tool.

Available tools:

search
- web search
- latest information

sql
- employees
- salaries
- departments
- company database

rag
- PDF knowledge base

calculator
- calculations
- percentages
- averages

Respond with ONLY:

search

OR

sql

OR

rag

OR

calculator

Task:
{step}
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

    return (
        response
        .choices[0]
        .message
        .content
        .strip()
        .lower()
    )