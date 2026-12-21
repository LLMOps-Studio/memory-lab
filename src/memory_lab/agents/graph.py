import operator
import os
from collections.abc import Sequence
from typing import Annotated, TypedDict

from evenbeam_sdk.client.auth import GatewayAuth
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from memory_lab.memory.chroma_store import LongTermMemory
from memory_lab.memory.fact_filter import FactFilter


# 1. Define State
class AgentState(TypedDict, total=False):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    user_id: str
    # A model name of the gateway; default OLLAMA_DEFAULT_MODEL.
    model: str
    # Written by the node for the caller: the fact saved this turn (or
    # None) and the facts recalled from long-term memory.
    saved_fact: str | None
    recalled_facts: list[str]


# Initialize LLM & Memory
ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11435")
model_name = os.getenv("OLLAMA_DEFAULT_MODEL", "phi3:latest")


class ChatModels:
    """One ChatOllama client for each model name, made on first use."""

    def __init__(self) -> None:
        self._clients: dict[str, ChatOllama] = {}

    def get(self, name: str | None) -> ChatOllama:
        name = name or model_name
        if name not in self._clients:
            # GatewayAuth sends LLM_API_KEY when the lab runs behind evenbeam-gateway.
            self._clients[name] = ChatOllama(
                base_url=ollama_host,
                model=name,
                temperature=0.3,
                **GatewayAuth.langchain_ollama_kwargs(),
            )
        return self._clients[name]


chat_models = ChatModels()
ltm = LongTermMemory()


# 2. Main Processing Node
def process_message_node(state: AgentState):
    """
    Retrieves long-term facts, combines them with the short-term conversation history,
    and generates a personalized response.
    """
    user_id = state["user_id"]
    messages = state["messages"]

    # Get the latest message from the user
    last_user_message = messages[-1].content if messages else ""

    # --- MEMORY EXTRACTION ---
    # Only statements about the user are saved; questions are not facts.
    saved_fact = last_user_message if FactFilter.is_fact(last_user_message) else None
    if saved_fact:
        ltm.save_fact(user_id, saved_fact)

    # --- MEMORY RETRIEVAL ---
    # Fetch relevant facts from ChromaDB
    facts = ltm.retrieve_relevant_facts(user_id, last_user_message)
    facts_str = "\n- ".join(facts) if facts else "No specific facts known yet."

    # --- PROMPT CONSTRUCTION ---
    sys_msg = SystemMessage(
        content=f"You are a helpful, highly personalized AI assistant.\n"
        f"You have a memory of the user. Use these retrieved facts to personalize your response:\n"
        f"- {facts_str}\n\n"
        f"Be conversational and natural. Do not explicitly say 'I see in my database'."
    )

    # Invoke LLM with System Prompt + Chat History (managed automatically by LangGraph)
    response = chat_models.get(state.get("model")).invoke([sys_msg] + messages)

    return {"messages": [response], "saved_fact": saved_fact, "recalled_facts": facts}


# 3. Build and Compile the Graph
def build_memory_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("process_message", process_message_node)
    workflow.set_entry_point("process_message")
    workflow.add_edge("process_message", END)

    # Checkpointer provides Short-Term Memory (Session Threading)
    memory_saver = MemorySaver()

    return workflow.compile(checkpointer=memory_saver)
