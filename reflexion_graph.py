from typing import List
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, ToolMessage
from langgraph.graph import END, MessageGraph

from chains import revisor_chain, first_responder_chain
from execute_tools import execute_tools

load_dotenv()

graph = MessageGraph()
MAX_ITERATIONS = 2

graph.add_node("draft", first_responder_chain)
graph.add_node("execute_tools", execute_tools)
graph.add_node("revisor", revisor_chain)


graph.add_edge("draft", "execute_tools")
graph.add_edge("execute_tools", "revisor")

def event_loop(state: List[BaseMessage]) -> str:
    count_tool_visits = sum(isinstance(item, ToolMessage) for item in state)
    num_iterations = count_tool_visits
    if num_iterations > MAX_ITERATIONS:
        return END
    return "execute_tools"

graph.add_conditional_edges("revisor", event_loop)
graph.set_entry_point("draft")

app = graph.compile()

print(app.get_graph().draw_mermaid())

response = app.invoke(
    "An architect in Bangalore has filed a lawsuit against a state government agency, claiming that the agency illegally cancelled a contract for the design and construction supervision of a new public library. The architect contends that the cancellation was a breach of contract and that they are owed significant fees for the work already completed and for damages." \
    "The government agency argues that the architect failed to meet critical deadlines, resulting in project delays and increased costs. They point to a clause in the contract that allows for termination due to non-performance. Furthermore, the agency asserts that the architect's designs were non-compliant with local building codes and safety regulations, necessitating a complete redesign and re-bidding of the project." \
    "This case, currently before the Karnataka High Court, revolves around the interpretation of the contract's terms, the burden of proof for establishing non-performance, and the extent of a government body's power to terminate a contract for public works. The outcome will be significant for architects, contractors, and government agencies involved in public procurement projects across India."

)

print(response[-1].tool_calls[0]["args"]["answer"])
print(response, "response")