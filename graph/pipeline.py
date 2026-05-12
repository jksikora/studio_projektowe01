from langgraph.graph import StateGraph, START, END
from graph.state import PipelineState
from agents.generator import generator_node
from agents.retriever import retriever_node
from agents.verifier import verifier_node
from agents.critic import critic_node


def build_pipeline():
    graph = StateGraph(PipelineState)

    graph.add_node("generator", generator_node)
    graph.add_node("retriever", retriever_node)
    graph.add_node("verifier", verifier_node)
    graph.add_node("critic", critic_node)

    graph.add_edge(START, "generator")
    graph.add_edge("generator", "retriever")
    graph.add_edge("retriever", "verifier")
    graph.add_edge("verifier", "critic")
    graph.add_edge("critic", END)

    return graph.compile()
