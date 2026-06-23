"""
==============================================================================
AI AGENT EVALUATION FRAMEWORK
==============================================================================

This script is a REAL evaluation harness for the multi-tool agent in this
repository (agent.py, tools.py, rag.py, sql_agent.py, planner.py,
executor.py, critic.py, memory.py, memory_retriever.py, fact_extractor.py).

It does NOT lint, audit, or statically analyze code. Every score below is
produced by importing the project's actual functions and running them
against real inputs (the real test.pdf, the real company.db, the real
Pinecone indexes, the real Groq-backed LLM calls) and then comparing the
real outputs against ground truth that is itself computed dynamically
(from the live database / live document) rather than hardcoded.

HOW TO RUN
----------
1. Place this file in the same folder as agent.py (the project root).
2. Make sure your .env contains GROQ_API_KEY and PINECONE_API_KEY.
3. Make sure you have already run create_db.py (SQL data) and
   upload_vectors.py (RAG embeddings) at least once.
4. Run:  python evaluation.py

WHAT HAPPENS IF SOMETHING IS MISSING
-------------------------------------
If a required package, API key, or index is unavailable, the affected
section is marked SKIPPED and excluded from the final average (instead of
silently scoring 0%, which would misrepresent a broken agent vs. an
incomplete evaluation environment). If a module imports fine but an
individual call fails at runtime (rate limit, transient error, bad output),
that specific test case is scored as a failure -- that IS a real signal
about the agent, not an environment problem.

SECTIONS
--------
1. Tool Routing Evaluation   (agent.choose_tool)
2. SQL Evaluation             (sql_agent.generate_sql + real company.db)
3. RAG Evaluation             (rag.load_pdf / chunk_text / retrieve_chunks)
4. Memory Evaluation          (fact_extractor + memory_retriever, real Pinecone)
5. Planner Evaluation         (planner.create_plan)
6. End-to-End Evaluation      (agent.run_agent, full pipeline)
7. Final weighted score + letter grade
==============================================================================
"""

import os
import sys
import glob
import json
import re
import time
import copy
import sqlite3
import importlib


# ==============================================================================
# 0. PROJECT DISCOVERY
# ==============================================================================
# We auto-locate the project root (the folder containing agent.py) so this
# evaluation file can be dropped anywhere near the project and still work.
# We then chdir into it, because several project modules use bare relative
# paths ("company.db", "memory.json", "test.pdf") that assume the working
# directory IS the project root.

def discover_project_root():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [here, os.getcwd()]

    for base in candidates:
        if os.path.isfile(os.path.join(base, "agent.py")):
            return base

    # one level deeper, in case the project lives in a subfolder
    for base in candidates:
        for sub in glob.glob(os.path.join(base, "*")):
            if os.path.isdir(sub) and os.path.isfile(os.path.join(sub, "agent.py")):
                return sub

    return here  # fall back, evaluation will report missing modules clearly


PROJECT_ROOT = discover_project_root()
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)


def discover_pdf():
    """Finds whatever PDF the RAG system was actually built from, instead of
    assuming a hardcoded filename. Used to build the RAG ground truth."""
    pdfs = sorted(glob.glob(os.path.join(PROJECT_ROOT, "*.pdf")))
    return pdfs[0] if pdfs else None


# ==============================================================================
# SAFE MODULE IMPORTS
# ==============================================================================
# Several project modules construct API clients (Groq, Pinecone) or load
# embedding models at import time. That means a missing package, missing
# API key, or missing network connection can raise DURING import, not just
# during a function call. We catch broadly and record the reason so the
# rest of the framework can degrade gracefully instead of crashing.

def safe_import(module_name):
    try:
        module = importlib.import_module(module_name)
        return module, None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


PROJECT_MODULES = [
    "config", "llm_client", "memory", "memory_retriever", "fact_extractor",
    "tools", "rag", "sql_agent", "planner", "executor", "critic", "agent",
]

MODULES = {}
for _name in PROJECT_MODULES:
    _mod, _err = safe_import(_name)
    MODULES[_name] = {"module": _mod, "error": _err}


# ==============================================================================
# GENERIC METRIC UTILITIES (used across multiple sections)
# ==============================================================================

def safe_div(numerator, denominator):
    """Division that returns 0.0 instead of raising on an empty test set."""
    return numerator / denominator if denominator else 0.0


def print_header(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def confusion_matrix(y_true, y_pred, labels):
    """
    A confusion matrix counts, for every (actual, predicted) label pair,
    how many test cases fell into that cell. The diagonal is correct
    predictions; everything off the diagonal is a specific kind of mistake
    (e.g. "agent picked 'search' when it should have picked 'rag'").
    """
    cm = {a: {p: 0 for p in labels} for a in labels}
    for t, p in zip(y_true, y_pred):
        if t not in cm:
            cm[t] = {lbl: 0 for lbl in labels}
        if p not in cm[t]:
            cm[t][p] = 0
        cm[t][p] += 1
    return cm


def print_confusion_matrix(cm, labels):
    print("\nConfusion Matrix (rows = actual tool, columns = predicted tool):")
    header = "ACTUAL\\PRED".ljust(14) + "".join(l[:9].rjust(10) for l in labels)
    print(header)
    for a in labels:
        row = a[:13].ljust(14) + "".join(str(cm.get(a, {}).get(p, 0)).rjust(10) for p in labels)
        print(row)


def precision_recall_per_class(cm, labels):
    """
    For a given class C:
      Precision = TP / (TP + FP)  -> "when the agent said C, how often was it right?"
      Recall    = TP / (TP + FN)  -> "of all the cases that were truly C, how many did it find?"
    TP = cm[C][C]
    FP = sum of cm[other][C] for other != C   (other classes wrongly predicted as C)
    FN = sum of cm[C][other] for other != C   (true C wrongly predicted as something else)
    """
    result = {}
    for lbl in labels:
        tp = cm.get(lbl, {}).get(lbl, 0)
        fp = sum(cm.get(other, {}).get(lbl, 0) for other in labels if other != lbl)
        fn = sum(cm.get(lbl, {}).get(other, 0) for other in labels if other != lbl)
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        result[lbl] = (precision, recall)
    return result


def run_sql(db_path, sql):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(sql)
    rows = cur.fetchall()
    conn.close()
    return rows


def normalize_result(rows):
    """
    Makes SQL result-set comparison order-insensitive and tolerant of
    int/float representation differences (e.g. 62000 vs 62000.0), so that
    two queries that are SEMANTICALLY equivalent (different column order,
    different float precision) are still recognised as a correctness match.
    This is "execution accuracy" style grading, standard in text-to-SQL
    evaluation, because comparing raw SQL strings would unfairly fail
    correct queries that are merely phrased differently.
    """
    norm = []
    for row in rows:
        norm_row = tuple(round(v, 2) if isinstance(v, float) else v for v in row)
        norm.append(norm_row)
    return sorted(norm, key=lambda r: [str(x) for x in r])


def results_match(expected, actual):
    return normalize_result(expected) == normalize_result(actual)


def parse_retrieved_chunks(rag_text):
    """
    rag.retrieve_chunks() formats each retrieved match as:
        SOURCE: <source>
        CHUNK: <chunk_id>
        SCORE: <score>
    This parses that real output (no reimplementation of retrieval logic)
    into an ordered list of dicts, preserving Pinecone's relevance ranking,
    so we can measure Accuracy@1 / Accuracy@3 against that ranking.
    """
    pattern = re.compile(
        r"SOURCE:\s*(?P<source>\S+)\s*\nCHUNK:\s*(?P<chunk>\S+)\s*\nSCORE:\s*(?P<score>[\d.]+)"
    )
    return [
        {"source": m.group("source"), "chunk": m.group("chunk"), "score": float(m.group("score"))}
        for m in pattern.finditer(rag_text)
    ]


def to_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def lexical_grounding(answer, context, min_token_len=3):
    """
    A lightweight, transparent proxy for "faithfulness" (the overlap-based
    technique used by RAG evaluation toolkits such as RAGAS). It measures
    what fraction of the meaningful words in the model's ANSWER also occur
    somewhere in the tool's CONTEXT (the retrieved/searched/queried
    evidence it was supposed to base the answer on). A low overlap suggests
    the model said things the tool output never supported, i.e. a possible
    hallucination. This is a heuristic, not a perfect classifier -- it is
    disclosed as such everywhere it is used.
    """
    stopwords = {
        "the", "is", "a", "an", "of", "to", "in", "on", "for", "and", "or",
        "was", "were", "are", "that", "this", "with", "as", "by", "be",
        "it", "its", "their", "there", "at", "from", "what", "which",
        "who", "you", "your", "i", "do", "not", "know", "answer", "question",
    }

    def tokens(text):
        return {
            w.strip(".,!?:;()\"'").lower()
            for w in text.split()
            if len(w) >= min_token_len and w.strip(".,!?:;()\"'").lower() not in stopwords
        }

    answer_tokens = tokens(answer)
    context_tokens = tokens(context)
    if not answer_tokens:
        return 1.0
    return len(answer_tokens & context_tokens) / len(answer_tokens)


# ==============================================================================
# 1. TOOL ROUTING EVALUATION
# ==============================================================================
# Benchmark covers every category the real router (agent.choose_tool) is
# designed to handle, drawn from its own documented categories plus a few
# generalization cases that are NOT in its prompt examples, so the test
# also checks generalization rather than just prompt memorization.

TOOL_ROUTING_BENCHMARK = [
    {"query": "What is Federated Learning?", "expected": "rag"},
    {"query": "Explain FedAvg", "expected": "rag"},
    {"query": "What is the role of communication in federated learning?", "expected": "rag"},
    {"query": "Summarize the lecture on federated learning", "expected": "rag"},
    {"query": "How many employees are there?", "expected": "sql"},
    {"query": "What is the average salary?", "expected": "sql"},
    {"query": "List all employees in the AI department", "expected": "sql"},
    {"query": "Who joined the company in 2025?", "expected": "sql"},
    {"query": "Latest AI news", "expected": "search"},
    {"query": "Who is the CEO of Google?", "expected": "search"},
    {"query": "Current weather in Thiruvananthapuram", "expected": "search"},
    {"query": "Recent OpenAI announcements", "expected": "search"},
    {"query": "2 + 2", "expected": "calculator"},
    {"query": "15 * 25", "expected": "calculator"},
    {"query": "10% of 500", "expected": "calculator"},
    {"query": "What is 144 divided by 12?", "expected": "calculator"},
    {"query": "Research AI internships in India", "expected": "planner"},
    {"query": "Compare top AI companies", "expected": "planner"},
    {"query": "Find AI certifications for students", "expected": "planner"},
    {"query": "Investigate the impact of AI on healthcare in India", "expected": "planner"},
    {"query": "Hello", "expected": "none"},
    {"query": "Good morning", "expected": "none"},
    {"query": "My name is David", "expected": "none"},
    {"query": "Tell me a joke", "expected": "none"},
]


def evaluate_tool_routing():
    print_header("1. TOOL ROUTING EVALUATION")
    agent_mod = MODULES["agent"]["module"]
    if agent_mod is None:
        print(f"SKIPPED - agent module unavailable: {MODULES['agent']['error']}")
        return None

    y_true, y_pred = [], []
    for case in TOOL_ROUTING_BENCHMARK:
        try:

            decision = agent_mod.choose_tool(
                case["query"]
            )

            decision = json.loads(
                decision
            )

            predicted = decision[
                "tool"
            ].strip().lower()

        except Exception as e:

            predicted = (
                f"ERROR:{type(e).__name__}"
            )

        y_true.append(case["expected"])
        y_pred.append(predicted)
        result = "PASS" if predicted == case["expected"] else "FAIL"
        print(f"  [{result}] '{case['query']}' -> expected={case['expected']:<10} predicted={predicted}")

    labels = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels)
    print_confusion_matrix(cm, labels)

    per_class = precision_recall_per_class(cm, labels)
    print("\nPer-class Precision / Recall:")
    for lbl in labels:
        p, r = per_class[lbl]
        print(f"  {lbl:<14} precision={p * 100:6.2f}%   recall={r * 100:6.2f}%")

    relevant_labels = [l for l in labels if l in set(y_true)]
    macro_p = safe_div(sum(per_class[l][0] for l in relevant_labels), len(relevant_labels))
    macro_r = safe_div(sum(per_class[l][1] for l in relevant_labels), len(relevant_labels))

    # Per-tool accuracy: of all test cases truly belonging to tool T,
    # what fraction did the router correctly assign to T?
    print("\nPer-Tool Accuracy:")
    for lbl in sorted(set(y_true)):
        idx = [i for i, t in enumerate(y_true) if t == lbl]
        correct_for_tool = sum(1 for i in idx if y_pred[i] == lbl)
        print(f"  {lbl:<14}: {safe_div(correct_for_tool, len(idx)) * 100:.2f}%")

    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = safe_div(correct, len(y_true)) * 100

    print(f"\nMacro Precision: {macro_p * 100:.2f}%   Macro Recall: {macro_r * 100:.2f}%")
    print(f"\nTool Routing Accuracy: {accuracy:.2f}%")
    return accuracy


# ==============================================================================
# 2. SQL EVALUATION
# ==============================================================================
# Each test case pairs a natural-language question with a hand-written
# REFERENCE SQL query for the same question. We never hardcode the expected
# numeric answer -- it is computed at evaluation time by executing the
# reference SQL against the real, live company.db. This means the ground
# truth always reflects the actual current contents of the database.

SQL_BENCHMARK = [
    {"question": "How many employees are there in total?",
     "reference_sql": "SELECT COUNT(*) FROM employees"},
    {"question": "What is the average salary of all employees?",
     "reference_sql": "SELECT AVG(salary) FROM employees"},
    {"question": "How many employees work in the AI department?",
     "reference_sql": "SELECT COUNT(*) FROM employees WHERE department='AI'"},
    {"question": "What is the highest salary in the company?",
     "reference_sql": "SELECT MAX(salary) FROM employees"},
    {"question": "What is the lowest salary in the company?",
     "reference_sql": "SELECT MIN(salary) FROM employees"},
    {"question": "List the names of employees who joined in 2025.",
     "reference_sql": "SELECT name FROM employees WHERE joining_year=2025"},
    {"question": "What is the total salary paid to all employees combined?",
     "reference_sql": "SELECT SUM(salary) FROM employees"},
    {"question": "How many distinct departments are there?",
     "reference_sql": "SELECT COUNT(DISTINCT department) FROM employees"},
    {"question": "Who has the highest salary in the company?",
     "reference_sql": "SELECT name FROM employees ORDER BY salary DESC LIMIT 1"},
    {"question": "How many employees joined before the year 2024?",
     "reference_sql": "SELECT COUNT(*) FROM employees WHERE joining_year < 2024"},
]


def evaluate_sql():
    print_header("2. SQL AGENT EVALUATION")
    sql_mod = MODULES["sql_agent"]["module"]
    if sql_mod is None:
        print(f"SKIPPED - sql_agent module unavailable: {MODULES['sql_agent']['error']}")
        return None

    db_path = os.path.join(PROJECT_ROOT, "company.db")
    if not os.path.isfile(db_path):
        print(f"SKIPPED - database not found at {db_path}. Run create_db.py first.")
        return None

    executed_ok, correct = [], []

    for case in SQL_BENCHMARK:
        try:
            expected_rows = run_sql(db_path, case["reference_sql"])
        except Exception as e:
            print(f"  ERROR computing ground truth for '{case['question']}': {e}")
            continue

        try:
            generated_sql = sql_mod.generate_sql(case["question"])
        except Exception as e:
            print(f"  [FAIL] '{case['question']}' -> SQL generation error: {e}")
            executed_ok.append(False)
            correct.append(False)
            continue

        try:
            actual_rows = run_sql(db_path, generated_sql)
            executed_ok.append(True)
        except Exception as e:
            print(f"  [FAIL] '{case['question']}' -> generated SQL did not execute: {generated_sql!r} ({e})")
            executed_ok.append(False)
            correct.append(False)
            continue

        match = results_match(expected_rows, actual_rows)
        correct.append(match)
        print(f"  [{'PASS' if match else 'FAIL'}] '{case['question']}'")
        print(f"        reference SQL : {case['reference_sql']}")
        print(f"        generated SQL : {generated_sql}")
        print(f"        expected rows : {expected_rows}   |   actual rows: {actual_rows}")

    total = len(executed_ok)
    # Execution Success Rate: did the generated SQL run at all without error?
    exec_rate = safe_div(sum(executed_ok), total) * 100
    # Query Correctness: of the queries that ran, did they return the right data?
    correctness = safe_div(sum(correct), total) * 100

    print(f"\nExecution Success Rate : {exec_rate:.2f}%")
    print(f"Query Correctness      : {correctness:.2f}%")
    print(f"\nSQL Accuracy: {correctness:.2f}%")
    return correctness


# ==============================================================================
# 3. RAG EVALUATION
# ==============================================================================
# Ground truth is NOT hardcoded. We run the project's own load_pdf() and
# chunk_text() against whichever PDF is actually in the project folder, then
# locate which real chunks contain a small set of domain keywords. Those
# chunk indices ARE the ground truth, because upload_vectors.py used the
# exact same two functions to build the embeddings stored in Pinecone.

RAG_ANCHORS = [
    ("What is Federated Learning?", "federated learning"),
    ("What is FedAvg in federated learning?", "fedavg"),
    ("How does communication work in federated learning?", "communication"),
    ("What does aggregation mean in federated learning?", "aggregation"),
    ("Why is privacy important in federated learning?", "privacy"),
]


def build_rag_benchmark(rag_mod, pdf_path):
    text = rag_mod.load_pdf(pdf_path)
    chunks = rag_mod.chunk_text(text)
    source_name = os.path.basename(pdf_path)

    benchmark = []
    for question, keyword in RAG_ANCHORS:
        matches = [i for i, c in enumerate(chunks) if keyword.lower() in c.lower()]
        if not matches:
            continue  # keyword isn't actually in this document build; skip rather than fabricate
        benchmark.append({
            "question": question,
            "expected_source": source_name,
            "expected_chunks": set(matches),  # any of these counts as a relevant hit (overlap windows)
            "primary_chunk": matches[0],       # single strictest match, for "Chunk Accuracy"
        })
    return benchmark, len(chunks)


def evaluate_rag():
    print_header("3. RAG RETRIEVAL EVALUATION")
    rag_mod = MODULES["rag"]["module"]
    if rag_mod is None:
        print(f"SKIPPED - rag module unavailable: {MODULES['rag']['error']}")
        return None

    pdf_path = discover_pdf()
    if pdf_path is None:
        print("SKIPPED - no PDF found in project root to build ground truth from.")
        return None

    try:
        benchmark, n_local_chunks = build_rag_benchmark(rag_mod, pdf_path)
    except Exception as e:
        print(f"SKIPPED - failed to build RAG benchmark from {pdf_path}: {e}")
        return None

    if not benchmark:
        print("SKIPPED - none of the anchor keywords were found in the document text.")
        return None

    # Sanity check: does the live Pinecone index look like it matches this PDF?
    try:
        stats = rag_mod.index.describe_index_stats()
        remote_count = stats.get("total_vector_count")
        if remote_count is not None and remote_count != n_local_chunks:
            print(f"  WARNING: locally re-chunking '{os.path.basename(pdf_path)}' produced "
                  f"{n_local_chunks} chunks, but the Pinecone index 'agent-rag' has "
                  f"{remote_count} vectors. If the PDF changed since the last "
                  f"upload_vectors.py run, chunk-index ground truth may be stale.")
    except Exception:
        pass  # non-fatal; index stats are a diagnostic, not a requirement

    hits_at_1, hits_at_3, source_hits, exact_chunk_hits = [], [], [], []

    for case in benchmark:
        try:
            raw_output = rag_mod.retrieve_chunks(case["question"])
            retrieved = parse_retrieved_chunks(raw_output)
        except Exception as e:
            print(f"  ERROR retrieving for '{case['question']}': {e}")
            retrieved = []

        top1 = retrieved[0] if retrieved else None
        top3 = retrieved[:3]

        hit1 = top1 is not None and to_int(top1["chunk"]) in case["expected_chunks"]
        hit3 = any(to_int(r["chunk"]) in case["expected_chunks"] for r in top3)
        src_hit = top1 is not None and top1["source"] == case["expected_source"]
        exact_hit = top1 is not None and to_int(top1["chunk"]) == case["primary_chunk"]

        hits_at_1.append(hit1)
        hits_at_3.append(hit3)
        source_hits.append(src_hit)
        exact_chunk_hits.append(exact_hit)

        print(f"  Q: '{case['question']}'")
        print(f"     expected chunk(s)~{sorted(case['expected_chunks'])} | "
              f"retrieved top-1 chunk={top1['chunk'] if top1 else '-'} | "
              f"[{'PASS' if hit1 else 'FAIL'}]")

    acc_at_1 = safe_div(sum(hits_at_1), len(hits_at_1)) * 100
    acc_at_3 = safe_div(sum(hits_at_3), len(hits_at_3)) * 100
    source_acc = safe_div(sum(source_hits), len(source_hits)) * 100
    chunk_acc = safe_div(sum(exact_chunk_hits), len(exact_chunk_hits)) * 100

    print(f"\nRetrieval Accuracy@1 : {acc_at_1:.2f}%   (relevant chunk ranked first)")
    print(f"Retrieval Accuracy@3 : {acc_at_3:.2f}%   (relevant chunk in top 3)")
    print(f"Source Accuracy      : {source_acc:.2f}%   (top-1 result from the correct document)")
    print(f"Chunk Accuracy       : {chunk_acc:.2f}%   (top-1 result is the single best chunk, exact match)")

    section_score = (acc_at_1 + acc_at_3 + source_acc + chunk_acc) / 4
    print(f"\nRAG Retrieval Accuracy: {section_score:.2f}%")
    return section_score


# ==============================================================================
# 4. MEMORY EVALUATION
# ==============================================================================
# Tests the full store -> retrieve -> answer pipeline using the real
# fact_extractor and memory_retriever modules, against the real Pinecone
# "agent-memory" index. Test vectors are deleted again afterward so the
# evaluation does not permanently pollute the user's real memory index.

MEMORY_BENCHMARK = [
    {"statement": "My favourite AI field is Computer Vision",
     "question": "What AI field am I interested in?", "keyword": "computer vision"},
    {"statement": "My name is Alice", "question": "What is my name?", "keyword": "alice"},
    {"statement": "I work in the Backend department",
     "question": "Which department do I work in?", "keyword": "backend"},
]


def evaluate_memory():
    print_header("4. SEMANTIC MEMORY EVALUATION")
    fact_mod = MODULES["fact_extractor"]["module"]
    mem_ret_mod = MODULES["memory_retriever"]["module"]
    llm_mod = MODULES["llm_client"]["module"]
    cfg_mod = MODULES["config"]["module"]

    missing = []
    if fact_mod is None:
        missing.append(f"fact_extractor ({MODULES['fact_extractor']['error']})")
    if mem_ret_mod is None:
        missing.append(f"memory_retriever ({MODULES['memory_retriever']['error']})")
    if missing:
        print("SKIPPED - " + "; ".join(missing))
        return None

    fact_correct, retrieval_correct, answer_correct = [], [], []
    inserted_ids = []

    for case in MEMORY_BENCHMARK:
        # ---- Fact Extraction Accuracy: does fact_extractor.extract_fact()
        # turn the raw statement into a fact that retains the key entity? ----
        try:
            fact = fact_mod.extract_fact(case["statement"])
        except Exception as e:
            print(f"  ERROR extracting fact for '{case['statement']}': {e}")
            fact = ""

        f_ok = fact.strip().upper() != "NONE" and case["keyword"] in fact.lower()
        fact_correct.append(f_ok)
        print(f"  Statement: '{case['statement']}'")
        print(f"     extracted fact: '{fact}'  [{'PASS' if f_ok else 'FAIL'}]")

        stored_text = (fact if f_ok else case["statement"]).strip()
        try:
            mem_ret_mod.save_memory_to_pinecone(stored_text, stored_text)
            inserted_ids.append(str(abs(hash(stored_text))))
            time.sleep(1.5)  # brief wait for Pinecone upsert to become queryable
        except Exception as e:
            print(f"  ERROR saving memory to Pinecone: {e}")

        # ---- Memory Retrieval Accuracy: does retrieve_memories() surface
        # the fact we just stored when asked the related question? ----
        try:
            retrieved = mem_ret_mod.retrieve_memories(case["question"])
        except Exception as e:
            print(f"  ERROR retrieving memory: {e}")
            retrieved = ""

        r_ok = case["keyword"] in retrieved.lower()
        retrieval_correct.append(r_ok)
        print(f"     question: '{case['question']}' -> retrieved: '{retrieved[:120]}'  "
              f"[{'PASS' if r_ok else 'FAIL'}]")

        # ---- Memory Answer Accuracy: given that retrieved memory, can the
        # LLM produce a final answer that actually uses it correctly? ----
        final_answer = ""
        if llm_mod is not None and cfg_mod is not None and retrieved and "no relevant memories" not in retrieved.lower():
            try:
                prompt = (
                    "Conversation memory:\n" + retrieved +
                    "\n\nQuestion: " + case["question"] +
                    "\n\nAnswer the question using ONLY the memory above. "
                    "If the memory does not contain the answer, say 'I do not know.'"
                )
                resp = llm_mod.client.chat.completions.create(
                    model=cfg_mod.MODEL_NAME,
                    messages=[{"role": "user", "content": prompt}],
                )
                final_answer = resp.choices[0].message.content
            except Exception as e:
                print(f"  ERROR generating memory answer: {e}")

        a_ok = case["keyword"] in final_answer.lower()
        answer_correct.append(a_ok)
        print(f"     final answer: '{final_answer[:120]}'  [{'PASS' if a_ok else 'FAIL'}]")
        print("  " + "-" * 60)

    if inserted_ids:
        try:
            mem_ret_mod.index.delete(ids=inserted_ids)
            print(f"\nCleaned up {len(inserted_ids)} test memory vector(s) from Pinecone.")
        except Exception as e:
            print(f"\nWARNING - could not clean up test memories from Pinecone: {e}")

    fact_acc = safe_div(sum(fact_correct), len(fact_correct)) * 100
    retrieval_acc = safe_div(sum(retrieval_correct), len(retrieval_correct)) * 100
    answer_acc = safe_div(sum(answer_correct), len(answer_correct)) * 100

    print(f"\nFact Extraction Accuracy : {fact_acc:.2f}%")
    print(f"Memory Retrieval Accuracy: {retrieval_acc:.2f}%")
    print(f"Memory Answer Accuracy   : {answer_acc:.2f}%")

    section_score = (fact_acc + retrieval_acc + answer_acc) / 3
    print(f"\nMemory Accuracy: {section_score:.2f}%")
    return section_score


# ==============================================================================
# 5. PLANNER EVALUATION
# ==============================================================================

PLANNER_BENCHMARK = [
    "Research AI internships in India",
    "Compare top AI companies",
    "Find AI certifications for students",
    "Investigate the impact of AI on healthcare in India",
    "Research scholarships available for AI students",
]

ALLOWED_PLANNER_TOOLS = {"search", "sql", "rag", "calculator"}


def evaluate_planner():
    print_header("5. PLANNER EVALUATION")
    planner_mod = MODULES["planner"]["module"]
    if planner_mod is None:
        print(f"SKIPPED - planner module unavailable: {MODULES['planner']['error']}")
        return None

    validity_flags, completeness_scores, tool_correctness_scores, quality_flags = [], [], [], []

    for task in PLANNER_BENCHMARK:
        try:
            raw_plan = planner_mod.create_plan(task)
        except Exception as e:
            print(f"  [FAIL] '{task}' -> planner error: {e}")
            validity_flags.append(False)
            completeness_scores.append(0.0)
            tool_correctness_scores.append(0.0)
            quality_flags.append(False)
            continue

        # JSON Validity: can the planner's raw text output even be parsed
        # as a non-empty JSON list of steps? A planner that returns broken
        # JSON cannot be executed at all by executor.py.
        try:
            steps = json.loads(raw_plan)
            valid_json = isinstance(steps, list) and len(steps) > 0
        except Exception:
            steps = []
            valid_json = False
        validity_flags.append(valid_json)

        if valid_json:
            # Step Completeness: fraction of steps containing BOTH the
            # "tool" and "query" keys that executor.py requires per step.
            complete_flags = [isinstance(s, dict) and "tool" in s and "query" in s for s in steps]
            completeness = safe_div(sum(complete_flags), len(steps))

            # Tool Correctness: fraction of steps whose declared tool is
            # one of the four tools executor.py actually knows how to run.
            valid_tool_flags = [isinstance(s, dict) and s.get("tool") in ALLOWED_PLANNER_TOOLS for s in steps]
            tool_correctness = safe_div(sum(valid_tool_flags), len(steps))
        else:
            completeness = 0.0
            tool_correctness = 0.0

        completeness_scores.append(completeness)
        tool_correctness_scores.append(tool_correctness)

        # Plan Quality: a strict composite -- valid JSON, every step
        # complete, every tool valid, and at least 2 steps (a genuine
        # multi-step plan rather than a trivial one-liner).
        good_plan = valid_json and completeness == 1.0 and tool_correctness == 1.0 and len(steps) >= 2
        quality_flags.append(good_plan)

        print(f"  Task: '{task}'")
        print(f"     valid_json={valid_json}  steps={len(steps) if valid_json else 0}  "
              f"completeness={completeness * 100:.0f}%  tool_correctness={tool_correctness * 100:.0f}%  "
              f"quality={'GOOD' if good_plan else 'WEAK'}")

    validity_rate = safe_div(sum(validity_flags), len(validity_flags)) * 100
    completeness_rate = safe_div(sum(completeness_scores), len(completeness_scores)) * 100
    tool_correctness_rate = safe_div(sum(tool_correctness_scores), len(tool_correctness_scores)) * 100
    quality_rate = safe_div(sum(quality_flags), len(quality_flags)) * 100

    print(f"\nJSON Validity        : {validity_rate:.2f}%")
    print(f"Step Completeness    : {completeness_rate:.2f}%")
    print(f"Tool Correctness     : {tool_correctness_rate:.2f}%")
    print(f"Plan Quality (strict): {quality_rate:.2f}%")

    section_score = (validity_rate + completeness_rate + tool_correctness_rate + quality_rate) / 4
    print(f"\nPlanner Accuracy: {section_score:.2f}%")
    return section_score


# ==============================================================================
# 6. END-TO-END AGENT EVALUATION
# ==============================================================================
# Runs the FULL pipeline (agent.run_agent) for one task per tool category.
# The SQL case's expected keyword is computed dynamically from the live
# database rather than hardcoded. chat_history / memory.json are snapshotted
# and restored afterward so this evaluation does not permanently alter the
# user's real conversation memory.

END_TO_END_BENCHMARK = [
    {"query": "What is Federated Learning?", "expected_tool": "rag",
     "expected_keyword": "federated learning", "check_source": True},
    {"query": "How many employees are there?", "expected_tool": "sql",
     "expected_keyword": None, "check_source": False, "dynamic_keyword_sql": "SELECT COUNT(*) FROM employees"},
    {"query": "What is 15 * 25?", "expected_tool": "calculator",
     "expected_keyword": "375", "check_source": False},
    {"query": "Research AI internships in India", "expected_tool": "planner",
     "expected_keyword": None, "check_source": False},
    {"query": "Hello, how are you?", "expected_tool": "none",
     "expected_keyword": None, "check_source": False},
]


def evaluate_end_to_end():
    print_header("6. END-TO-END AGENT EVALUATION")
    agent_mod = MODULES["agent"]["module"]
    tools_mod = MODULES["tools"]["module"]
    memory_mod = MODULES["memory"]["module"]

    if agent_mod is None:
        print(f"SKIPPED - agent module unavailable: {MODULES['agent']['error']}")
        return None

    # Snapshot real memory so the live pipeline can run safely.
    memory_backup = copy.deepcopy(memory_mod.chat_history) if memory_mod is not None else None

    db_path = os.path.join(PROJECT_ROOT, "company.db")
    cases = copy.deepcopy(END_TO_END_BENCHMARK)
    for c in cases:
        if c.get("dynamic_keyword_sql") and os.path.isfile(db_path):
            try:
                rows = run_sql(db_path, c["dynamic_keyword_sql"])
                c["expected_keyword"] = str(rows[0][0])
            except Exception:
                pass

    results = []

    for case in cases:
        try:
            predicted_tool = agent_mod.choose_tool(case["query"]).strip().lower()
        except Exception as e:
            predicted_tool = f"ERROR:{type(e).__name__}"
        tool_ok = predicted_tool == case["expected_tool"]

        try:
            answer = agent_mod.run_agent(case["query"])
        except Exception as e:
            answer = f"ERROR: {e}"

        answer_ok = (case["expected_keyword"].lower() in answer.lower()) if case["expected_keyword"] else None

        # Fetch the real tool output independently (via tools.py) so we can
        # check source citation and grounding against genuine evidence,
        # without needing run_agent() to expose its internal tool_output.
        tool_output = None
        if tools_mod is not None:
            try:
                if case["expected_tool"] == "rag":
                    tool_output = tools_mod.rag_tool(case["query"])
                elif case["expected_tool"] == "search":
                    tool_output = tools_mod.search_tool(case["query"])
                elif case["expected_tool"] == "sql":
                    tool_output = tools_mod.sql_tool(case["query"])
            except Exception:
                tool_output = None

        source_ok = None
        if case["check_source"] and tool_output is not None:
            retrieved = parse_retrieved_chunks(tool_output)
            expected_source = os.path.basename(discover_pdf() or "")
            source_ok = bool(retrieved) and retrieved[0]["source"] == expected_source

        hallucinated = None
        if tool_output:
            grounding = lexical_grounding(answer, tool_output)
            admits_unknown = "i do not know" in answer.lower()
            hallucinated = (grounding < 0.30) and (not admits_unknown)

        results.append({
            "query": case["query"], "tool_ok": tool_ok, "answer_ok": answer_ok,
            "source_ok": source_ok, "hallucinated": hallucinated,
        })

        print(f"  Query: '{case['query']}'")
        print(f"     tool: expected={case['expected_tool']} predicted={predicted_tool}  [{'PASS' if tool_ok else 'FAIL'}]")
        if answer_ok is not None:
            print(f"     answer check (expects '{case['expected_keyword']}'): [{'PASS' if answer_ok else 'FAIL'}]")
        if source_ok is not None:
            print(f"     source citation check: [{'PASS' if source_ok else 'FAIL'}]")
        if hallucinated is not None:
            print(f"     grounding/hallucination check: [{'HALLUCINATED' if hallucinated else 'GROUNDED'}]")
        print(f"     answer (truncated): {answer[:150]!r}")
        print("  " + "-" * 60)

    # Restore the user's real memory exactly as it was before this run.
    if memory_mod is not None and memory_backup is not None:
        memory_mod.chat_history.clear()
        memory_mod.chat_history.extend(memory_backup)
        memory_mod.save_memory(memory_mod.chat_history)

    tool_acc = safe_div(sum(r["tool_ok"] for r in results), len(results)) * 100

    answer_checks = [r["answer_ok"] for r in results if r["answer_ok"] is not None]
    answer_acc = safe_div(sum(answer_checks), len(answer_checks)) * 100 if answer_checks else None

    source_checks = [r["source_ok"] for r in results if r["source_ok"] is not None]
    source_acc = safe_div(sum(source_checks), len(source_checks)) * 100 if source_checks else None

    hallucination_checks = [r["hallucinated"] for r in results if r["hallucinated"] is not None]
    hallucination_rate = safe_div(sum(hallucination_checks), len(hallucination_checks)) * 100 if hallucination_checks else 0.0

    # Task Success Rate: tool routing AND (when there's a deterministic
    # expected keyword) the answer must both be correct.
    success_flags = []
    for r in results:
        ok = r["tool_ok"]
        if r["answer_ok"] is not None:
            ok = ok and r["answer_ok"]
        success_flags.append(ok)
    task_success = safe_div(sum(success_flags), len(success_flags)) * 100

    print(f"\nTask Success Rate : {task_success:.2f}%")
    print(f"Answer Accuracy   : {answer_acc:.2f}%" if answer_acc is not None else "Answer Accuracy   : N/A")
    print(f"Source Accuracy   : {source_acc:.2f}%" if source_acc is not None else "Source Accuracy   : N/A")
    print(f"Hallucination Rate: {hallucination_rate:.2f}%  (heuristic, lower is better)")

    components = [task_success]
    if answer_acc is not None:
        components.append(answer_acc)
    if source_acc is not None:
        components.append(source_acc)
    components.append(100 - hallucination_rate)
    section_score = sum(components) / len(components)

    print(f"\nEnd-to-End Accuracy: {section_score:.2f}%")
    return section_score


# ==============================================================================
# 7. FINAL SCORE
# ==============================================================================

def main():
    print_header("AI AGENT EVALUATION FRAMEWORK")
    print(f"Project root: {PROJECT_ROOT}")
    print("\nModule availability:")
    for name, info in MODULES.items():
        status = "OK" if info["module"] is not None else f"UNAVAILABLE ({info['error']})"
        print(f"  {name:<18}: {status}")

    scores = {
        "Tool Routing": evaluate_tool_routing(),
        "SQL": evaluate_sql(),
        "RAG": evaluate_rag(),
        "Memory": evaluate_memory(),
        "Planner": evaluate_planner(),
        "End-to-End": evaluate_end_to_end(),
    }

    print_header("7. FINAL SCORE")
    for name, value in scores.items():
        print(f"  {name:<14}: {value:.2f}%" if value is not None else f"  {name:<14}: SKIPPED")

    available = {k: v for k, v in scores.items() if v is not None}
    skipped = [k for k, v in scores.items() if v is None]

    if skipped:
        print(f"\nNote: {len(skipped)}/6 categories were skipped (missing credentials, "
              f"packages, or data) and are excluded from the overall average: {', '.join(skipped)}")

    overall = sum(available.values()) / len(available) if available else 0.0
    completeness_note = "" if len(available) == 6 else f" (computed from {len(available)}/6 categories)"

    if overall >= 90:
        grade = "A"
    elif overall >= 80:
        grade = "B"
    elif overall >= 70:
        grade = "C"
    elif overall >= 60:
        grade = "D"
    else:
        grade = "F"

    print("\n" + "=" * 78)
    print(f"OVERALL AGENT SCORE: {overall:.2f}%{completeness_note}")
    print(f"Grade: {grade}")
    print("=" * 78)


if __name__ == "__main__":
    main()