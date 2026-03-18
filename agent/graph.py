# =========================
# BUILD GRAPH
# =========================
from langgraph.graph import StateGraph, END

from agent.state import AgentState
from agent.nodes import (
    analyze_node,
    mongo_query_node,
    vector_query_node,
    mongo_node,
    vector_node,
    merge_node,
    answer_node,
    quality_node,
    should_retry,
)

graph = StateGraph(AgentState)

graph.add_node("analyze", analyze_node)
graph.add_node("mongo_query", mongo_query_node)
graph.add_node("vector_query", vector_query_node)
graph.add_node("mongo", mongo_node)
graph.add_node("vector", vector_node)
graph.add_node("merge", merge_node)
graph.add_node("answer", answer_node)
graph.add_node("quality", quality_node)

graph.set_entry_point("analyze")

graph.add_edge("analyze", "mongo_query")
graph.add_edge("analyze", "vector_query")
graph.add_edge("vector_query", "vector")
graph.add_edge("mongo_query", "mongo")
graph.add_edge("vector", "merge")
graph.add_edge("mongo", "merge")
graph.add_edge("merge", "answer")
graph.add_edge("answer", "quality")

# Retry: go back to answer with quality feedback (same results, improved answer).
graph.add_conditional_edges(
    "quality",
    should_retry,
    {
        "retry": "answer",
        "end": END,
    },
)

app = graph.compile()

# Invoke with full initial state to avoid KeyError in nodes:
#   from agent.state import initial_state
#   app.invoke(initial_state("your query"))