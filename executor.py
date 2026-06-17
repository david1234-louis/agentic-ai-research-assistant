import json
from tools import (
    search_tool,
    sql_tool,
    rag_tool,
    calculator_tool
)


from llm_client import client
from config import MODEL_NAME




def execute_plan(plan):

    try:

        steps = json.loads(plan)

    except Exception as e:

        return f"Planner returned invalid JSON: {e}"

    results = []

    for step in steps:

        tool = step["tool"]

        query = step["query"]

        print("\nTool:", tool)
        print("Query:", query)

        if tool == "search":

            result = search_tool(query)

        elif tool == "sql":

            result = sql_tool(query)

        elif tool == "rag":

            result = rag_tool(query)

        elif tool == "calculator":

            result = calculator_tool(query)

        else:

            result = f"Unknown tool: {tool}"

        results.append(
            f"""
STEP:
{query}

TOOL:
{tool}

RESULT:
{result}
"""
        )

    return "\n".join(results)