from rag import retrieve_chunks
import sqlite3
import re
import ast
import operator

from sql_agent import generate_sql
import ast
import operator
from ddgs import DDGS

def search_tool(query):

    results = []

    with DDGS() as ddgs:

        for i, r in enumerate(
            ddgs.text(query, max_results=5),
            start=1
        ):

            results.append(
                f"""
SOURCE #{i}

Title:
{r.get('title', 'N/A')}

URL:
{r.get('href', 'N/A')}

Body:
{r.get('body', 'N/A')}
"""
            )

    return "\n".join(results)

def calculator_tool(expression):
    expression = expression.lower()

    expression = expression.replace(
        "what is",
        ""
    )

    expression = expression.replace(
        "calculate",
        ""
    )

    expression = expression.replace(
        "?",
        ""
    )
    percent_match = re.match(
        r"(\d+)\s*%\s*of\s*(\d+)",
        expression
    )

    if percent_match:

        percent = float(
            percent_match.group(1)
        )

        value = float(
            percent_match.group(2)
        )

        return (percent / 100) * value
    expression = expression.strip()
    operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }

    def evaluate(node):

        if isinstance(node, ast.Num):
            return node.n

        elif isinstance(node, ast.BinOp):
            return operators[type(node.op)](
                evaluate(node.left),
                evaluate(node.right)
            )

        elif isinstance(node, ast.UnaryOp):
            return operators[type(node.op)](
                evaluate(node.operand)
            )

        else:
            raise ValueError(
                "Invalid expression"
            )

    try:

        tree = ast.parse(
            expression,
            mode="eval"
        )

        return evaluate(tree.body)

    except Exception:

        return "Invalid expression"
def document_tool(query):

    with open("text.txt", "r") as f:
        return f.read()
def rag_tool(query):

    retrieved = retrieve_chunks(query)

    return f"""
Retrieved Knowledge:

{retrieved}

Please cite the SOURCE and CHUNK numbers
used when answering.
"""


def sql_tool(question):

    sql_query = generate_sql(
        question
    )

    print("\nGenerated SQL:")

    print(sql_query)

    conn = sqlite3.connect(
        "company.db"
    )

    cursor = conn.cursor()

    try:

        cursor.execute(sql_query)

        results = cursor.fetchall()

        conn.close()

        return f"""
SQL Query:
{sql_query}

Results:
{results}
"""

    except Exception as e:

        conn.close()

        return str(e)
