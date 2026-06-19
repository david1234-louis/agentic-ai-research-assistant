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

Your job is to select the correct tool.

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
- facts not stored in PDFs
- weather
- general knowledge not contained in uploaded documents

Examples:

Latest AI news
→ search

Who is the CEO of Google?
→ search

Recent OpenAI updates
→ search

Weather in Delhi
→ search


2. calculator

Use for:

- arithmetic
- mathematics
- equations
- percentages
- square roots
- powers
- mathematical word problems

Examples:

2 + 2
→ calculator|2+2

15 * 25
→ calculator|15*25

10% of 500
→ calculator|(10/100)*500

What is the square root of 16?
→ calculator|16**0.5

What is the square root of 4 divided by 2 the whole multiplied by 4?
→ calculator|((4**0.5)/2)*4


IMPORTANT:

If the selected tool is calculator,
respond EXACTLY in this format:

calculator|<python_expression>

Rules:

- Expression must be valid Python syntax
- Use ** for powers
- Use parentheses when needed
- Convert square roots to **0.5
- Return ONLY the expression
- Do not explain


3. rag

Use for questions about uploaded PDF documents.

Examples:

What is Federated Learning?
→ rag

Explain FedAvg
→ rag

Summarize Lecture 1
→ rag

What are the advantages of FL?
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


5. planner

Use for:

- research tasks
- multi-step tasks
- investigations
- finding opportunities
- collecting information
- comparisons

Examples:

Research AI internships in India
→ planner

Compare top AI companies
→ planner

Find AI certifications for students
→ planner

Research biomedical AI in India
→ planner


6. none

Use when no tool is required.

Examples:

Hello
→ none

Good morning
→ none

My name is David
→ none

Tell me a joke
→ none


RESPONSE FORMAT:

If the correct tool is calculator:

calculator|<python_expression>

Examples:

calculator|15*25

calculator|(10/100)*500

calculator|((4**0.5)/2)*4

For ALL OTHER tools return ONLY ONE WORD:

search

OR

rag

OR

sql

OR

planner

OR

none

Do not explain.
Do not use markdown.
Return only the response.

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

        return "none"

def run_agent(query):
    decision = choose_tool(query)

    expression = None

    if "|" in decision:

        tool, expression = decision.split(
            "|",
            1
        )

    else:

        tool = decision

    print("\nChosen Tool:", tool)

    if expression:

        print(
            "\nExpression:",
            expression
        )

    # Tool Execution



    if tool == "search":

        tool_output = search_tool(query)

    elif tool == "calculator":

         tool_output = calculator_tool(
        expression
    )
         return f"The result is {tool_output}"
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

    return answer
   