import json

from tools import (
    search_tool,
    sql_tool,
    rag_tool,
    calculator_tool
)


def execute_plan(plan):

    try:

        steps = json.loads(plan)

    except Exception as e:

        return (
            f"Planner returned invalid JSON: {e}"
        )

    # Planner must return a list

    if not isinstance(steps, list):

        return (
            "Planner did not return "
            "a valid list of steps."
        )

    results = []

    valid_tools = [
        "search",
        "sql",
        "rag",
        "calculator"
    ]

    for step in steps:

        # Each step must be a dictionary

        if not isinstance(step, dict):

            print(
                "\nSkipping invalid step:"
            )

            print(step)

            continue

        tool = step.get("tool")

        query = step.get("query")

        # Required fields check

        if not tool or not query:

            print(
                "\nSkipping invalid step:"
            )

            print(step)

            continue

        # Tool validation

        if tool not in valid_tools:

            print(
                f"\nInvalid tool: {tool}"
            )

            continue

        print("\nTool:", tool)
        print("Query:", query)

        try:

            if tool == "search":

                result = search_tool(query)

            elif tool == "sql":

                result = sql_tool(query)

            elif tool == "rag":

                result = rag_tool(query)

            elif tool == "calculator":

                result = calculator_tool(query)

            else:

                result = (
                    f"Unknown tool: {tool}"
                )

        except Exception as e:

            result = (
                f"Tool execution failed: {e}"
            )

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

    if not results:

        return (
            "No valid plan steps were executed."
        )

    return "\n".join(results)