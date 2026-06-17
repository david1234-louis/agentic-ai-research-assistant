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
    You are an AI agent.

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
   - facts not stored in the PDF
   - anything requiring web search

   Examples:

   Latest AI news
   → search

   Who is the CEO of Google?
   → search

   Recent OpenAI updates
   → search

   Current weather
   → search

    2. calculator

   Use for:

   - arithmetic
   - mathematics
   - equations
   - percentages

   Examples:

   2 + 2
   → calculator

   15 * 25
   → calculator

   10% of 500
   → calculator

   3. rag

   Use for questions about
   uploaded PDF documents.

   Examples:

   What is Federated Learning?
   → rag

   Summarize Lecture 1
   → rag

   Explain FedAvg
   → rag

    

    4. sql

   Use for questions about:

   - employees
   - salaries
   - departments
   - company database
   - joining year

   Examples:

   How many employees are there?
   → sql

   What is the average salary?
   → sql

   List all AI employees
   → sql

   Who joined in 2025?
   → sql

    5. none

   Use when no tool is needed.

   Examples:

   Hello
   → none

   My name is David
   → none

   Tell me a joke
   → none
   6. planner

Use for:

- research tasks
- multi-step tasks
- investigation
- finding opportunities
- collecting information

Examples:

Research AI internships in India
→ planner

Compare top AI companies
→ planner

Find AI certifications for students
→ planner
Respond with ONLY ONE WORD:

search

OR

calculator

OR

rag

OR

sql

OR

planner

OR

none
    Question:
    {query}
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

    return response.choices[0].message.content.strip().lower()

def run_agent(query):

    tool = choose_tool(query)
    print("\nChosen Tool:", tool)

    # Tool Execution



    if tool == "search":

        tool_output = search_tool(query)

    elif tool == "calculator":

        tool_output = calculator_tool(query)

    elif tool == "rag":

        tool_output = rag_tool(query)
       

    elif tool == "none":

        tool_output = "No tool was required."

    elif tool == "sql":

         tool_output = sql_tool(query)

    elif tool == "planner":


        print("\nCreating plan...")

        plan = create_plan(query)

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

12. If SOURCE and CHUNK are provided, include them in the answer.
13. Add a citation section at the end:

Source:
<source>

Chunk:
<chunk>

14. Do not remove SOURCE or CHUNK information.

Answer the user's question.
"""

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

    return answer
   