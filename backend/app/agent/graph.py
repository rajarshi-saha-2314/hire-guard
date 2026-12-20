"""Build and compile the LangGraph pipeline.

redact_pii -> extract_fields -> rule_check -> ml_score -> retrieve_similar_scams -> route
    route --fast_scam / fast_safe--> build_fast_result --> guardrail_check -> END
    route --uncertain-------------> llm_reasoner ------> guardrail_check -> END
"""

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from app.agent import nodes
from app.agent.state import AnalysisState
from app.db.session import SessionLocal
from app.llm.client import get_structured_model
from app.ml.predict import predict_proba
from app.rag.retriever import search
from app.schemas.llm import LLMReasoning


def build_graph(deps: nodes.GraphDeps):
    graph = StateGraph(AnalysisState)
    graph.add_node("redact_pii", nodes.redact_pii_node)
    graph.add_node("extract_fields", nodes.extract_fields_node)
    graph.add_node("rule_check", nodes.rule_check_node)
    graph.add_node("ml_score", nodes.make_ml_score_node(deps))
    graph.add_node("retrieve_similar_scams", nodes.make_retrieve_node(deps))
    graph.add_node("route", nodes.route_node)
    graph.add_node("build_fast_result", nodes.build_fast_result)
    graph.add_node("llm_reasoner", nodes.make_llm_reasoner(deps))
    graph.add_node("guardrail_check", nodes.guardrail_check)

    graph.add_edge(START, "redact_pii")
    graph.add_edge("redact_pii", "extract_fields")
    graph.add_edge("extract_fields", "rule_check")
    graph.add_edge("rule_check", "ml_score")
    graph.add_edge("ml_score", "retrieve_similar_scams")
    graph.add_edge("retrieve_similar_scams", "route")
    graph.add_conditional_edges(
        "route",
        nodes.route_after,
        {"build_fast_result": "build_fast_result", "llm_reasoner": "llm_reasoner"},
    )
    graph.add_edge("build_fast_result", "guardrail_check")
    graph.add_edge("llm_reasoner", "guardrail_check")
    graph.add_edge("guardrail_check", END)
    return graph.compile()


def _retrieve(text: str):
    # Each retrieval gets its own short-lived session; the graph is shared across requests.
    with SessionLocal() as db:
        return search(db, text)


def default_deps() -> nodes.GraphDeps:
    return nodes.GraphDeps(
        predict=predict_proba,
        retrieve=_retrieve,
        reasoner=lambda: get_structured_model(LLMReasoning),
    )


@lru_cache(maxsize=1)
def get_graph():
    """The production graph, compiled once per process."""
    return build_graph(default_deps())
