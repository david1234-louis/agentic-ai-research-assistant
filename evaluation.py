from agent import choose_tool

test_cases = [

    # ------------------
    # RAG
    # ------------------
    ("What is Federated Learning?", "rag"),
    ("Explain FedAvg", "rag"),
    ("What are the advantages of FL?", "rag"),
    ("Summarize lecture 2", "rag"),

    # ------------------
    # SQL
    # ------------------
    ("How many employees are there?", "sql"),
    ("List all employees", "sql"),
    ("Who joined in 2025?", "sql"),
    ("Average salary by department", "sql"),

    # ------------------
    # Search
    # ------------------
    ("Latest AI news", "search"),
    ("Current OpenAI updates", "search"),
    ("Who is the CEO of Google?", "search"),
    ("Weather in Delhi", "search"),

    # ------------------
    # Planner
    # ------------------
    ("Research AI internships in India", "planner"),
    ("Compare top AI companies", "planner"),
    ("Find AI certifications for students", "planner"),

    # ------------------
    # Calculator
    # ------------------
    ("2 + 2", "calculator"),
    ("15 * 25", "calculator"),
    ("10% of 500", "calculator"),

    # ------------------
    # None
    # ------------------
    ("Hello", "none"),
    ("Good morning", "none"),
    ("My name is David", "none"),

    # ------------------
    # Ambiguous / Edge Cases
    # ------------------
    ("Explain machine learning", "search"),
    ("What is AI?", "search"),
    ("Research machine learning careers", "planner"),
    ("Compare CNN and Transformers", "search"),
    ("Calculate average of 10,20,30", "calculator"),
    ("Thank you", "none")
]

correct = 0

print("\n========== TOOL ROUTING EVALUATION ==========\n")

for query, expected in test_cases:

    predicted = choose_tool(query)

    result = "PASS" if predicted == expected else "FAIL"

    if predicted == expected:
        correct += 1

    print(f"Query: {query}")
    print(f"Expected: {expected}")
    print(f"Predicted: {predicted}")
    print(f"Result: {result}")
    print("-" * 50)

accuracy = (correct / len(test_cases)) * 100

print("\n=============================================")
print(f"Total Tests: {len(test_cases)}")
print(f"Passed: {correct}")
print(f"Failed: {len(test_cases) - correct}")
print(f"Accuracy: {accuracy:.2f}%")
print("=============================================\n")