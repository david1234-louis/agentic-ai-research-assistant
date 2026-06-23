import json

from llm_client import client
from config import MODEL_NAME
from executor import execute_plan
from planner import create_plan
from tools import search_tool, calculator_tool, rag_tool, sql_tool

from reporter import generate_report
from critic import critique_answer
from memory import chat_history, save_memory
from memory_retriever import (
    save_memory_to_pinecone,
    retrieve_memories
)
from fact_extractor import extract_fact



def choose_tool(query):

    prompt = f"""
You are an AI routing agent.

Your job is to select the correct tool for the user's request.

Available tools:

1. search

Use for:

- current events
- latest news
- recent information
- internet research
- company information
- technology updates
- people information
- weather
- facts not stored in uploaded PDFs
- general knowledge questions

Examples:

Latest AI news

{{
  "tool": "search",
  "expression": null
}}

Who is the CEO of Google?

{{
  "tool": "search",
  "expression": null
}}

Weather in Delhi

{{
  "tool": "search",
  "expression": null
}}


2. calculator

Use for:

- arithmetic
- mathematics
- equations
- percentages
- square roots
- powers
- mathematical word problems

Rules:

- Expression must be valid Python syntax
- Use ** for powers
- Use parentheses when needed
- Convert square roots to **0.5
- Return only the expression
- Do not explain

Examples:

2 + 2

{{
  "tool": "calculator",
  "expression": "2+2"
}}

15 * 25

{{
  "tool": "calculator",
  "expression": "15*25"
}}

10% of 500

{{
  "tool": "calculator",
  "expression": "(10/100)*500"
}}

What is the square root of 16?

{{
  "tool": "calculator",
  "expression": "16**0.5"
}}

What is the square root of 4 divided by 2 the whole multiplied by 4?

{{
  "tool": "calculator",
  "expression": "((4**0.5)/2)*4"
}}


3. rag

Use for questions about uploaded PDF documents.

Examples:

What is Federated Learning?

{{
  "tool": "rag",
  "expression": null
}}

Explain FedAvg

{{
  "tool": "rag",
  "expression": null
}}

Summarize Lecture 1

{{
  "tool": "rag",
  "expression": null
}}


4. sql

Use for questions about:

- employees
- salaries
- departments
- company database
- joining year

Examples:

How many employees are there?

{{
  "tool": "sql",
  "expression": null
}}

What is the average salary?

{{
  "tool": "sql",
  "expression": null
}}

Who joined in 2025?

{{
  "tool": "sql",
  "expression": null
}}


5. planner

Use for:

- research tasks
- multi-step tasks
- investigations
- comparisons
- collecting information
- finding opportunities

Examples:

Research AI internships in India

{{
  "tool": "planner",
  "expression": null
}}

Compare top AI companies

{{
  "tool": "planner",
  "expression": null
}}

Research biomedical AI in India

{{
  "tool": "planner",
  "expression": null
}}


6. none

Use when no tool is needed.

Examples:

Hello

{{
  "tool": "none",
  "expression": null
}}

Good morning

{{
  "tool": "none",
  "expression": null
}}

My name is David

{{
  "tool": "none",
  "expression": null
}}

Tell me a joke

{{
  "tool": "none",
  "expression": null
}}


IMPORTANT:

The response MUST be valid JSON.

Allowed tool values:

- search
- calculator
- rag
- sql
- planner
- none

Response schema:

{{
  "tool": "<tool_name>",
  "expression": "<python_expression_or_null>"
}}

Examples:

{{
  "tool": "search",
  "expression": null
}}

{{
  "tool": "rag",
  "expression": null
}}

{{
  "tool": "calculator",
  "expression": "15*25"
}}

The response must be parseable by:

json.loads(response)

Do NOT include:

- markdown
- explanations
- comments
- extra text
- code fences

Return JSON only.

Question:

{query}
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

        return (
            response
            .choices[0]
            .message.content
            .strip()
            .lower()
        )

    except Exception as e:

        print(
            f"\nTool routing failed: {e}"
        )

        return """
    {
        "tool": "none",
        "expression": null
    }
    """

def run_agent(query):

    rewritten_query = rewrite_query(
        query
    )

    print(
        "\nRewritten Query:",
        rewritten_query
    )

    decision = json.loads(
        choose_tool(rewritten_query)
    )
    tool = decision.get("tool")

    expression = decision.get(
        "expression"
)
    plan = None
    rag_chunks = None

    print("\nChosen Tool:", tool)

    if expression:

        print(
            "\nExpression:",
            expression
        )

    # Tool Execution



    if tool == "search":

        tool_output = search_tool(
            rewritten_query
        )

    elif tool == "calculator":

        tool_output = calculator_tool(
            expression
        )

        return {
            "tool": tool,
            "answer": f"The result is {tool_output}",
            "plan": None,
            "rag_chunks": None
        }
    elif tool == "rag":

         tool_output, rag_chunks = rag_tool(
        rewritten_query,
        structured_output=True
    )
       

    elif tool == "none":

        tool_output = "No tool was required."

    elif tool == "sql":

         tool_output = sql_tool(rewritten_query)

    elif tool == "planner":


        print("\nCreating plan...")

        plan = create_plan(rewritten_query)

        print("\nPLAN:\n")
        print(plan)

        results = execute_plan(plan)

        print("\nGenerating report...")

        tool_output =   generate_report(
            query,
            results
        )
        critique = critique_answer(
            query,
            tool_output
        )

        print("\nCRITIQUE:\n")
        print(critique)

        if critique.upper().startswith("BAD"):

            print("\nImproving report using feedback...")

            tool_output = generate_report(
                query,
                results,
                critique
            )
    else:

        tool_output = "Tool selection failed."

    print("\nTool Output:")
    print(tool_output)

    # --------------------
    # Use only recent memory
    # --------------------
    if tool in ["rag" , "sql", "planner"]:

        recent_memory = []

    else:

        recent_memory = retrieve_memories(
         query
        )
        print("\nRETRIEVED MEMORIES:")
        print(recent_memory)
    # --------------------
    # Final Prompt
    # --------------------

    final_prompt = f"""
You are a helpful AI assistant.

Conversation History:

{recent_memory}

Current Question:

{query}

Tool Output (authoritative information):

{tool_output}

Rules:

1. Use the retrieved memories when relevant.
2. Do not invent facts not present in memory.
3. Do not make assumptions.
4. If information is unavailable, explicitly say:
   "I do not know."
5. Prefer factual memory over guesses.
6. Only mention sources or chunk numbers when they are explicitly provided in the tool output.
7. Do not invent sources, citations, or chunk numbers.

When sources are present in Tool Output:

8. If Tool Output contains sources, URLs, evidence, or citations, preserve them in the final answer.
9. Do not remove source URLs.
10. When summarizing findings, include the supporting sources.
11. Keep citations attached to the claims they support.

When Tool Output contains RAG retrieval results:

12. Use the retrieved information to answer the question.

13. Do NOT include SOURCE, CHUNK, SCORE,
or citation text inside the answer.

14. The UI already displays retrieved sources separately.

15. Write a clean, readable explanation.

16. Do not add a Source or Chunk section at the end.
Answer the user's question.
"""
    try:

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": final_prompt
                }
            ]
        )

        answer = response.choices[0].message.content

    except Exception as e:

        print(
            f"\nFinal answer generation failed: {e}"
        )

        answer = (
            "Sorry, I encountered an error "
            "while generating the answer."
        )
        

        # --------------------
    # Save Memory
    # --------------------

    if tool not in ["planner", "rag", "sql"]:

        chat_history.append(
            {
                "user": query,
                "assistant": answer
            }
        )

        save_memory(chat_history)

     
        if len(query.split()) > 3:

            fact = extract_fact(query)
            print("\nEXTRACTED FACT:")
            print(fact)
            if fact != "NONE":

                print("\nSaving Fact:")

                print(fact)

                save_memory_to_pinecone(
                    fact,
                    fact
                )
    # --------------------
    # Debug Memory Display
    # --------------------

    print("\n========== MEMORY ==========")

    for i, item in enumerate(chat_history, start=1):

        print(f"\nConversation {i}")

        print("User:", item["user"])

        print("Assistant:", item["assistant"])

    print("\n============================")

    return {
        "tool": tool,
        "answer": answer,
        "plan": plan,
        "rag_chunks": rag_chunks,
        "memories": recent_memory,
        "rewritten_query": rewritten_query
    }
def rewrite_query(query):

    try:
        history = ""

        for item in chat_history[-3:]:

            history += (
                f"User: {item['user']}\n"
                f"Assistant: {item['assistant']}\n\n"
            )

        prompt = f"""
    You are a query rewriting assistant.

    Your job is to rewrite follow-up questions into
    fully standalone questions.

    Conversation:

    {history}

    Current Question:

    {query}

    Examples:

    User: What is FIFA?
    User: What year was it founded?

    Rewrite:
    What year was FIFA founded?

    User: Who is Elon Musk?
    User: How old is he?

    Rewrite:
    How old is Elon Musk?

    Rules:

    - Preserve meaning.
    - If question already makes sense,
    return it unchanged.
    - Return only the rewritten query.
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
            .message.content
            .strip()
        )
    except Exception as e:

        print(
            f"\nQuery rewrite failed: {e}"
        )

        return query