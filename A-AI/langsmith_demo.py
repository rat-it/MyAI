# uv add langsmith

# setx LANGCHAIN_API_KEY "<your-langsmith-api-key>"
# setx LANGCHAIN_TRACING_V2 "true"
# setx LANGCHAIN_PROJECT "Trial"

import os
from typing import TypedDict
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END

# ==============================
# Enable LangSmith Tracing
# ==============================
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "Trial"

# ==============================
# LLM
# ==============================
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0.3,
    base_url="http://127.0.0.1:11435"
)

# ==============================
# STATE
# ==============================
class AgentState(TypedDict):
    query: str
    route: str
    result: str


# ==============================
# ROUTER NODE
# ==============================
def router(state: AgentState) -> AgentState:
    query = state["query"]

    prompt = f"""
Classify the query into one of:
- math
- history
- coding

Return ONLY one word.

Query: {query}
"""

    response = llm.invoke(prompt).content.strip().lower()

    if "math" in response:
        route = "math"
    elif "history" in response:
        route = "history"
    else:
        route = "coding"

    return {**state, "route": route}


# ==============================
# AGENTS
# ==============================
def math_agent(state: AgentState) -> AgentState:
    query = state["query"]

    response = llm.invoke(
        f"You are a mathematician. Solve step-by-step:\n{query}"
    )

    return {**state, "result": response.content}


def history_agent(state: AgentState) -> AgentState:
    query = state["query"]

    response = llm.invoke(
        f"You are a historian. Provide a factual answer:\n{query}"
    )

    return {**state, "result": response.content}


def coding_agent(state: AgentState) -> AgentState:
    query = state["query"]

    response = llm.invoke(
        f"You are a senior software engineer. Help with this:\n{query}"
    )

    return {**state, "result": response.content}


# ==============================
# ROUTING LOGIC
# ==============================
def route_decision(state: AgentState):
    if state["route"] == "math":
        return "math_agent"
    elif state["route"] == "history":
        return "history_agent"
    else:
        return "coding_agent"


# ==============================
# GRAPH BUILD
# ==============================
builder = StateGraph(AgentState)

builder.add_node("router", router)
builder.add_node("math_agent", math_agent)
builder.add_node("history_agent", history_agent)
builder.add_node("coding_agent", coding_agent)

builder.set_entry_point("router")

builder.add_conditional_edges(
    "router",
    route_decision,
    {
        "math_agent": "math_agent",
        "history_agent": "history_agent",
        "coding_agent": "coding_agent",
    },
)

builder.add_edge("math_agent", END)
builder.add_edge("history_agent", END)
builder.add_edge("coding_agent", END)

graph = builder.compile()

# ==============================
# RUN LOOP
# ==============================
def main():
    print("\nLANGGRAPH + LANGSMITH MULTI-AGENT SYSTEM\n")

    while True:
        user_input = input(">>> ")

        if user_input.lower() in ["exit", "quit"]:
            break

        result = graph.invoke({"query": user_input})

        print("\n[FINAL ANSWER]")
        print(result["result"])
        print("\n" + "-" * 50)


if __name__ == "__main__":
    main()