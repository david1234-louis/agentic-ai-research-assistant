# Multi-Tool AI Agent with Planning, RAG, SQL, Reflection and Semantic Memory

## Overview

An agentic AI system built using Groq LLMs that can:

- Route user queries to appropriate tools
- Search the web
- Query structured databases using SQL
- Retrieve information from PDFs using RAG
- Plan and execute multi-step research tasks
- Critique and improve its own answers
- Store and retrieve semantic memories using Pinecone

The project demonstrates core AI agent engineering concepts including tool use, planning, retrieval, memory systems, reflection loops, and evaluation.

---

## Features

### Tool Router
Automatically selects the most appropriate tool:

- Search
- SQL
- RAG
- Calculator
- Planner

### Search Tool

Uses DuckDuckGo Search (DDGS) for:

- Current information
- Research tasks
- Latest news

### SQL Agent

Converts natural language into SQL queries.

Example:

User:
```

How many employees are there?

```

Generated SQL:
```

SELECT COUNT(\*) FROM employees;

```

### RAG System

Retrieves information from uploaded PDFs using:

- Sentence Transformers
- Pinecone Vector Database

### Planner

Breaks complex tasks into steps.

Example:

```

Research AI internships in India

```

↓

```

1. Search internship opportunities
2. Search required skills
3. Search application platforms
4. Generate report

```

### Reflection Loop

Agent critiques its own reports.

```

Report
↓
Critic
↓
Feedback
↓
Improved Report

```

### Semantic Memory

Stores important conversations in Pinecone and retrieves relevant memories during future interactions.

---

## Architecture

```text
User Query
     │
     ▼
Agent Router
     │
 ┌───┼─────────────┐
 │   │             │
 ▼   ▼             ▼

Search SQL RAG

     │
     ▼

 Planner
     │
     ▼

 Executor
     │
     ▼

 Reporter
     │
     ▼

  Critic
     │
     ▼

Final Answer

     ▲
     │

Semantic Memory
(Pinecone)
```

## Project Structure

```text
simple_agentic_ai/
│
├── agent.py
├── main.py
│
├── planner.py
├── executor.py
├── step_router.py
├── reporter.py
├── critic.py
│
├── tools.py
├── sql_agent.py
├── rag.py
│
├── memory.py
├── memory_retriever.py
│
├── llm_client.py
├── config.py
│
├── company.db
│
├── evaluation.py
│
└── requirements.txt
```

## Technologies Used

- Python
- Groq API
- Pinecone
- Sentence Transformers
- SQLite
- DuckDuckGo Search
- Transformers
- PyPDF

## Installation

### Clone Repository

```bash
git clone <repo-url>
cd simple_agentic_ai
```

### Create Environment

```bash
python -m venv venv
```

### Activate Environment

Windows:

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Environment Variables

Create `.env`

```env
GROQ_API_KEY=your_key
PINECONE_API_KEY=your_key
```

## Example Queries

### Search

```
Latest AI news
```

### SQL

```
How many employees are there?
```

### RAG

```
Explain Federated Learning
```

### Planning

```
Research AI internships in India
```

## Evaluation

Current evaluation focuses on:

- Tool Routing Accuracy
- Memory Retrieval Accuracy
- SQL Generation Accuracy
- Planning Success Rate

## Future Improvements

- JSON-based planning
- Better memory filtering
- SQL validation layer
- Reranking for RAG retrieval
- Streamlit UI
- Automated testing
- Docker deployment

## Learning Outcomes

This project helped me learn:

- Agent Architectures
- Retrieval-Augmented Generation (RAG)
- Vector Databases
- Semantic Memory
- LLM Tool Use
- Planning and Execution
- Reflection Loops
- Evaluation of AI Systems