# evaluation.py

from agent import run_agent

test_cases = [
    {
        "question": "What AI field am I interested in?",
        "expected": ["computer vision"]
    },
    {
        "question": "What do you know about me?",
        "expected": ["david", "medical imaging"]
    },
    {
        "question": "How many employees are there?",
        "expected": []
    }
]

for test in test_cases:

    print("\n" + "=" * 50)

    print("QUESTION:")
    print(test["question"])

    answer = run_agent(
        test["question"]
    )

    print("\nANSWER:")
    print(answer)

    score = 0

    for keyword in test["expected"]:

        if keyword.lower() in answer.lower():
            score += 1

    print(
        f"\nScore: {score}/{len(test['expected'])}"
    )