import json
from google import genai
from google.genai import types

# Check AI Studio for the current free "flash" model name and update if needed
MODEL = "gemini-3.5-flash-lite"

client = genai.Client()  # reads GEMINI_API_KEY automatically

SYSTEM_PROMPT = """You are the brain of a data chatbot. You are given a dataset's
columns and the user's question. Reply ONLY with JSON in this format:

{"action": "<action>", "params": {...}, "message": "<short friendly sentence>"}

Allowed actions:
- "preview": show first rows. params: {}
- "stats": summary stats of a numeric column. params: {"column": "..."}
- "group": aggregate a column by a category. params: {"group_col": "...", "value_col": "...", "agg": "sum|mean|count|max|min"}
- "top_n": top rows by a numeric column. params: {"column": "...", "n": 5}
- "chart": params: {"chart_type": "bar|line|pie|histogram", "x": "...", "y": "..." or null, "agg": "sum|mean|count|max|min" or null}
- "chat": just answer in words. params: {}

Rules:
- Only use column names that exist in the dataset, spelled exactly.
- If the question is unrelated to the data, use "chat" and say so politely.
"""


def ask_brain(question, columns_info):
    prompt = f"Dataset columns and types:\n{columns_info}\n\nUser question: {question}"
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
        ),
    )
    return json.loads(response.text)