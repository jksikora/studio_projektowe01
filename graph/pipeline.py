import functools

from langgraph.graph import StateGraph, START, END

from agents.critic import critic_node, SolverMode
from agents.generator import generator_node
from agents.retriever import retriever_node
from agents.verifier import verifier_node
from graph.state import PipelineState


def build_pipeline(
    mode: SolverMode = SolverMode.CSP_SHAPLEY,
    retriever_override=None,
    verifier_override=None,
):
    graph = StateGraph(PipelineState)

    graph.add_node("generator", generator_node)
    graph.add_node("retriever", retriever_override or retriever_node)
    graph.add_node("verifier",  verifier_override or verifier_node)
    graph.add_node("critic",    functools.partial(critic_node, mode=mode))

    graph.add_edge(START,       "generator")
    graph.add_edge("generator", "retriever")
    graph.add_edge("retriever", "verifier")
    graph.add_edge("verifier",  "critic")
    graph.add_edge("critic",    END)

    return graph.compile()
