# test.py — test the product Q&A agent (plan → mongo/vector → answer).

import os
import re

# Load .env so OPENAI_API_KEY and MONGODB_URI are set for the agent.
from dotenv import load_dotenv
load_dotenv()

# =========================
# AGENT (optional)
# =========================
def get_agent():
    try:
        from agent.state import initial_state
        from agent.graph import app
        return app, initial_state
    except ImportError as e:
        return None, None


# =========================
# LEGACY: Mongo-only fallback when agent not used
# =========================
try:
    from pymongo import MongoClient
    from pymongo.errors import PyMongoError, ServerSelectionTimeoutError
except ModuleNotFoundError:
    MongoClient = None
    PyMongoError = Exception
    ServerSelectionTimeoutError = Exception

MONGO_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
DB_NAME = os.getenv("DB_NAME", "baking")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "products")


def get_collection():
    if MongoClient is None:
        return None
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
        client.admin.command("ping")
        return client[DB_NAME][COLLECTION_NAME]
    except (ServerSelectionTimeoutError, PyMongoError):
        return None


def format_product(product):
    def fmt_related(x):
        if not x:
            return None
        if isinstance(x, list) and x and isinstance(x[0], dict):
            return [f"{i.get('name')} ({i.get('url')})" for i in x]
        return x

    return f"""
Name: {product.get('name')}
Price: {product.get('price')}
Rating: {product.get('rating')}
Description: {product.get('description')}

Ingredients: {product.get('ingredients')}
Specs: {product.get('specs')}

Also Bought: {fmt_related(product.get('also_bought'))}
You May Also Like: {fmt_related(product.get('you_may_also_like'))}
"""


# =========================
# RUN AGENT AND FORMAT ANALYSIS + ANSWER
# =========================
def run_agent_and_show_analysis(query: str) -> str:
    app, initial_state = get_agent()
    if app is None or initial_state is None:
        return (
            "Agent not available (install langgraph and agent deps).\n"
            "Falling back to simple Mongo-only handling."
        )

    try:
        state = app.invoke(initial_state(query))
    except Exception as e:
        return f"Agent error: {e}"

    # Analyzed result: plan + what each query/execution node produced
    plan = state.get("plan") or {}
    mongo_query = state.get("mongo_query") or {}
    vector_query = state.get("vector_query") or {}
    mongo_results = state.get("mongo_results") or []
    vector_results = state.get("vector_results") or []

    def _names(items, max_show=5):
        names = []
        for i, x in enumerate(items):
            if i >= max_show:
                names.append(f"  ... and {len(items) - max_show} more")
                break
            if isinstance(x, dict):
                names.append(f"  - {x.get('name', '(no name)')}")
            else:
                names.append(f"  - {x}")
        return names if names else ["  (none)"]

    lines = [
        "--- Analyzed result ---",
        f"Query: {query}",
        "",
        "Plan:",
        f"  MongoDB needed: {plan.get('needs_mongo', False)}",
        f"  Vectorstore needed: {plan.get('needs_vector', False)}",
        f"  Out of scope: {plan.get('out_of_scope', False)}",
        f"  Needs clarification: {plan.get('needs_clarification', False)}",
        "",
        "Result from mongo_query_node:",
    ]
    if mongo_query:
        spec = mongo_query.get("spec")
        limit = mongo_query.get("limit")
        if spec or limit is not None:
            lines.append(f"  spec: {spec}")
            lines.append(f"  limit: {limit}")
        else:
            lines.append("  (empty — Mongo branch was skipped or no-op)")
    else:
        lines.append("  (empty)")

    lines.extend([
        "",
        "Result from vector_query_node:",
    ])
    if vector_query:
        q = vector_query.get("query", "")
        top_k = vector_query.get("top_k")
        if q or top_k is not None:
            lines.append(f"  query: \"{q}\"")
            lines.append(f"  top_k: {top_k}")
        else:
            lines.append("  (empty — Vector branch was skipped or no-op)")
    else:
        lines.append("  (empty)")

    lines.extend([
        "",
        "Result from mongo_node:",
        f"  count: {len(mongo_results)}",
    ])
    lines.extend(_names(mongo_results))

    lines.extend([
        "",
        "Result from vector_node:",
        f"  count: {len(vector_results)}",
    ])
    lines.extend(_names(vector_results))

    # Final answer (full E2E)
    answer = state.get("answer") or ""
    if answer:
        lines.extend([
            "",
            "--- Final answer ---",
            answer,
        ])

    return "\n".join(lines)


# =========================
# CHAT LOGIC: agent first, then legacy fallback for simple commands
# =========================
def handle_query(query: str) -> str:
    q = (query or "").strip()
    if not q:
        return "Ask a question about our baking products (e.g. 'cheapest mix', 'best scones')."

    # Use agent: show analyzed result only (mongo/vector need + queries).
    return run_agent_and_show_analysis(q)


# =========================
# TERMINAL CHAT LOOP
# =========================
def chat():
    print("====================================")
    print("🧪 Product Q&A Agent Test")
    print("Type 'exit' to quit")
    print("====================================")

    app, _ = get_agent()
    if app is None:
        print("(Agent not loaded; only simple Mongo fallback would run.)")

    while True:
        user_input = input("\nYou: ").strip()

        if not user_input:
            continue
        if user_input.lower() == "exit":
            print("Bye 👋")
            break

        response = handle_query(user_input)
        print("\nBot:", response)


# =========================
# RUN
# =========================
if __name__ == "__main__":
    chat()
