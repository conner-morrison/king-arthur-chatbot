from typing import TypedDict, List, Dict, Any


# =========================
# STATE
# =========================
class AgentState(TypedDict):
    query: str
    conversation_history: List  # list of {"role": "user"|"assistant", "content": "..."}
    plan: Dict
    mongo_query: Dict
    vector_query: Dict
    mongo_results: List
    vector_results: List
    final_results: List
    answer: str
    quality: Dict
    retries: int


# Safe defaults for optional / derived keys. Use when invoking the graph.
def initial_state(
    query: str,
    retries: int = 0,
    conversation_history: list | None = None,
) -> dict:
    return {
        "query": query,
        "conversation_history": conversation_history if conversation_history is not None else [],
        "plan": {},
        "mongo_query": {},
        "vector_query": {},
        "mongo_results": [],
        "vector_results": [],
        "final_results": [],
        "answer": "",
        "quality": {},
        "retries": retries,
    }
