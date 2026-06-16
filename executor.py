# executor.py

from tools import (
    search_tool,
    sql_tool,
    rag_tool,
    calculator_tool
)

from step_router import choose_tool_for_step

from llm_client import client
from config import MODEL_NAME


def rewrite_query(step):

    prompt = f"""
    Convert this task into a short query.

    Task:
    {step}

    Return only the query.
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
    )


def execute_plan(plan):

    steps = plan.split("\n")

    results = []

    for step in steps:

        step = step.strip()

        if len(step) == 0:
            continue

        # Remove numbering
        step = step.split(".", 1)[-1].strip()

        # Select tool first
        tool = choose_tool_for_step(step)

        # Create query based on tool
        if tool == "search":

            query = rewrite_query(step)

        else:

            query = step

        print("\nOriginal Step:", step)
        print("Tool Selected:", tool)
        print("Query:", query)

        # Execute tool

        if tool == "search":

            result = search_tool(query)

        elif tool == "sql":

            result = sql_tool(query)

        elif tool == "rag":

            result = rag_tool(query)

        elif tool == "calculator":

            result = calculator_tool(query)

        else:

            result = search_tool(query)

        results.append(
            f"""
STEP:
{step}

TOOL:
{tool}

QUERY:
{query}

RESULT:
{result}
"""
        )

    return "\n".join(results)