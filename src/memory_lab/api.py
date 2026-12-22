import os
import uuid
from pathlib import Path

from evenbeam_sdk.observability.instrumentation import instrument_app
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage

from memory_lab.agents.graph import build_memory_graph
from memory_lab.eval.consistency import (
    DEFAULT_SCENARIOS,
    ConsistencyReport,
    load_scenarios,
    run_consistency_suite,
)
from memory_lab.memory.feedback_db import FeedbackDB
from memory_lab.models import (
    ChatRequest,
    ChatResponse,
    ConsistencyRequest,
    FeedbackRecord,
    FeedbackRequest,
)

app = FastAPI(
    title="Memory Lab API",
    description="Evenbeam laboratory for testing context retention and conversational memory.",
    version="1.0.0",
)
instrument_app(app)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv(
        "CORS_ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:3000"
    ).split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Initialize the graph globally so the MemorySaver instance
# persists across API requests for active sessions.
memory_graph = build_memory_graph()
feedback_db = FeedbackDB(os.getenv("FEEDBACK_DB_PATH", "feedback.db"))
SCENARIOS_PATH = os.getenv("CONSISTENCY_SCENARIOS_PATH", str(DEFAULT_SCENARIOS))


@app.get("/health")
def health_check():
    """Confirms the laboratory API is up and running."""
    return {"status": "healthy", "service": "memory-lab"}


@app.post("/chat", summary="Send a message and test memory retention")
def chat_with_memory(request: ChatRequest) -> ChatResponse:
    """Processes a chat message using the real LangGraph memory agent."""
    try:
        # Map the frontend session_id to LangGraph's thread_id for short-term memory
        config = {"configurable": {"thread_id": request.session_id}}

        # We use a hardcoded user_id for the lab, consistent with the UI
        initial_state = {
            "messages": [HumanMessage(content=request.message)],
            "user_id": "api_user_01",
        }
        if request.model:
            initial_state["model"] = request.model

        # Invoke the graph. The checkpointer automatically injects previous history.
        result = memory_graph.invoke(initial_state, config=config)

        # Extract the final AI response
        ai_msg = result["messages"][-1].content

        return ChatResponse(
            response=ai_msg,
            session_id=request.session_id,
            saved_fact=result.get("saved_fact"),
            recalled_facts=result.get("recalled_facts") or [],
        )
    # Any failure in the graph/LLM call should be a clean 500, not an
    # unhandled exception crashing the request.
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Chat execution failed: {e!s}")


@app.post("/feedback", summary="Rate one answer: accurate (1) or wrong (-1)")
def log_feedback(request: FeedbackRequest) -> FeedbackRecord:
    """Stores a rating of the memory retrieval for one answer."""
    feedback_id = feedback_db.log_feedback(
        request.session_id, request.user_message, request.ai_response, request.rating
    )
    return FeedbackRecord(
        id=feedback_id, session_id=request.session_id, rating=request.rating
    )


@app.post("/consistency", summary="Run the scripted recall scenarios")
def run_consistency(request: ConsistencyRequest) -> ConsistencyReport:
    """Runs each scenario on a new thread and reports the share of recall
    turns that name the stated fact, with its Wilson interval."""
    try:
        scenarios = load_scenarios(Path(SCENARIOS_PATH))
        return run_consistency_suite(
            memory_graph, scenarios, uuid.uuid4().hex[:8], request.model
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Consistency run failed: {e!s}")
