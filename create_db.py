import sqlite3

conn = sqlite3.connect("company.db")

cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS employees (
    id INTEGER PRIMARY KEY,
    name TEXT,
    department TEXT,
    salary INTEGER,
    joining_year INTEGER
)
""")

employees = [
    ("David", "AI", 60000, 2025),
    ("John", "Backend", 55000, 2024),
    ("Sarah", "AI", 70000, 2023),
    ("Mike", "Frontend", 50000, 2025),
    ("Emma", "AI", 75000, 2022)
]

cursor.executemany(
    """
    INSERT INTO employees
    (name, department, salary, joining_year)
    VALUES (?, ?, ?, ?)
    """,
    employees
)

conn.commit()

conn.close()

print("Database created.")