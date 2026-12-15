from unittest.mock import patch

from fastapi.testclient import TestClient

from memory_lab.api import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "service": "memory-lab"}


def test_chat_missing_message_returns_422():
    response = client.post("/chat", json={"session_id": "s1"})
    assert response.status_code == 422


@patch("memory_lab.api.memory_graph.invoke")
def test_chat_success(mock_invoke):
    # The API only reads .content off the last message, so a lightweight
    # stand-in is enough -- it doesn't need to be a real BaseMessage.
    ai_message = type("Msg", (), {"content": "Nice to meet you!"})()
    mock_invoke.return_value = {"messages": [ai_message]}

    response = client.post(
        "/chat", json={"session_id": "s1", "message": "Hi, I'm Alex."}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["response"] == "Nice to meet you!"
    assert data["session_id"] == "s1"


@patch("memory_lab.api.memory_graph.invoke")
def test_chat_pipeline_failure_returns_500(mock_invoke):
    mock_invoke.side_effect = RuntimeError("ollama connection refused")

    response = client.post("/chat", json={"session_id": "s1", "message": "Hi"})

    assert response.status_code == 500
    assert "ollama connection refused" in response.json()["detail"]


def test_metrics_endpoint_exposes_prometheus_data():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert b"http_requests_total" in response.content


@patch("memory_lab.api.memory_graph.invoke")
def test_chat_returns_memory_writes_and_passes_the_model(mock_invoke):
    ai_message = type("Msg", (), {"content": "Hi Elif."})()
    mock_invoke.return_value = {
        "messages": [ai_message],
        "saved_fact": "My name is Elif.",
        "recalled_facts": ["My name is Elif."],
    }

    response = client.post(
        "/chat",
        json={"session_id": "s1", "message": "My name is Elif.", "model": "phi3:mini"},
    )

    data = response.json()
    assert data["saved_fact"] == "My name is Elif."
    assert data["recalled_facts"] == ["My name is Elif."]
    assert mock_invoke.call_args.args[0]["model"] == "phi3:mini"


@patch("memory_lab.api.feedback_db")
def test_feedback_is_stored(mock_db):
    mock_db.log_feedback.return_value = "f-1"

    response = client.post(
        "/feedback",
        json={
            "session_id": "s1",
            "user_message": "q",
            "ai_response": "a",
            "rating": -1,
        },
    )

    assert response.status_code == 200
    assert response.json() == {"id": "f-1", "session_id": "s1", "rating": -1}
    mock_db.log_feedback.assert_called_once_with("s1", "q", "a", -1)


def test_feedback_rating_must_be_one_or_minus_one():
    response = client.post(
        "/feedback",
        json={"session_id": "s1", "user_message": "q", "ai_response": "a", "rating": 5},
    )
    assert response.status_code == 422


@patch("memory_lab.api.memory_graph.invoke")
def test_consistency_run_uses_a_new_thread(mock_invoke):
    ai_message = type("Msg", (), {"content": "Your name is Elena."})()
    mock_invoke.return_value = {"messages": [ai_message]}

    response = client.post("/consistency", json={})

    assert response.status_code == 200
    report = response.json()
    assert report["total_recall_turns"] > 0
    threads = {
        c.kwargs["config"]["configurable"]["thread_id"]
        for c in mock_invoke.call_args_list
    }
    assert all(len(t.rsplit("_", 1)[-1]) == 8 for t in threads)
