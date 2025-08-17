from typing import List
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, ToolMessage, HumanMessage
from langgraph.graph import END, START, StateGraph 

from chains import revisor_chain, first_responder_chain
from tools import execute_tools
from schema import GraphState  

load_dotenv()


graph = StateGraph(GraphState)
MAX_ITERATIONS = 2


def start_chain_node(state: GraphState) -> GraphState:
    user_message = state["messages"][-1].content if state["messages"] else ""
    response = first_responder_chain.invoke([HumanMessage(content=user_message)])
    
    
    state["messages"].append(response)
    return state

def tool_execution_node(state: GraphState) -> GraphState:
    last_message = state["messages"][-1]
    tool_results = execute_tools([last_message])
    
    state["messages"].extend(tool_results)
    return state

def revisor_node(state: GraphState) -> GraphState:
    response = revisor_chain.invoke(state["messages"])
    state["messages"].append(response)
    return state


graph.add_node("start_chain", start_chain_node)
graph.add_node("tool_execution", tool_execution_node)
graph.add_node("revisor", revisor_node)


graph.add_edge(START, "start_chain")
graph.add_edge("start_chain", "tool_execution")
graph.add_edge("tool_execution", "revisor")


def event_loop(state: GraphState) -> str:
    count_tool_visits = sum(isinstance(msg, ToolMessage) for msg in state["messages"])
    if count_tool_visits > MAX_ITERATIONS:
        return END
    return "tool_execution"

graph.add_conditional_edges("revisor", event_loop)


app = graph.compile()

print(app.get_graph().draw_mermaid())


initial_state = {
    "messages": [HumanMessage(content="An architect in Bangalore has filed a lawsuit against a state government agency...")],
    "search_queries": [],
    "answer": "",
    "references": [],
    "reflection_missing": "",
    "reflection_superfluous": ""
}

response = app.invoke(initial_state)
print(response["messages"][-1].tool_calls[0]["args"]["answer"])
