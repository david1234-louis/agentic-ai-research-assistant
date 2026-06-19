from llm_client import client
from config import MODEL_NAME


def generate_sql(question):

    prompt = f"""
    You are a SQL expert.

    Database schema:

    employees(
        id,
        name,
        department,
        salary,
        joining_year
    )

    Convert the user's question
    into a READ-ONLY SQL query.

    Rules:
    - Only use SELECT statements.
    - Never generate INSERT.
    - Never generate UPDATE.
    - Never generate DELETE.
    - Never generate DROP.
    - Never generate ALTER.
    - Never modify the database.

    Return ONLY executable SQL.

    Do not use markdown.
    Do not use ```sql.
    Do not provide explanations.
    Return only the SQL statement.

    Question:
    {question}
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

        sql_query = (
            response
            .choices[0]
            .message.content
        )

    except Exception as e:

        print(
            f"\nSQL generation failed: {e}"
        )

        return (
            "SELECT 'SQL generation failed'"
        )

    sql_query = sql_query.replace(
        "```sql",
        ""
    )

    sql_query = sql_query.replace(
        "```",
        ""
    )

    sql_query = sql_query.strip()

    dangerous_keywords = [
        "DROP",
        "DELETE",
        "UPDATE",
        "INSERT",
        "ALTER",
        "TRUNCATE",
        "CREATE"
    ]

    for keyword in dangerous_keywords:

        if keyword in sql_query.upper():

            print(
                "\nBlocked unsafe SQL:"
            )

            print(sql_query)

            return (
                "SELECT 'Blocked unsafe query'"
            )

    return sql_query