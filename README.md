<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/evenbeam/evenbeam/main/docs/brand/evenbeam-logo-dark.svg">
    <img alt="Evenbeam" src="https://raw.githubusercontent.com/evenbeam/evenbeam/main/docs/brand/evenbeam-logo.svg" height="48">
  </picture>
</p>

# evenbeam-memory

> Part of **[Evenbeam](https://github.com/evenbeam/evenbeam)**: open-source platform to build, evaluate and safely ship LLM agents.

_Formerly LLMOps Studio._

**Tests if a model keeps and uses facts in a conversation: short-term memory of a session and long-term facts in ChromaDB.**

> This README uses ASD-STE100 Simplified Technical English.

## How it works

```mermaid
flowchart LR
    Req["POST /chat"] --> Graph["LangGraph graph"]
    Graph --> STM["MemorySaver<br/>history of the session"]
    Graph --> Facts["long-term facts<br/>(ChromaDB)"]
    Facts --> Prompt["system prompt + facts + history"]
    STM --> Prompt
    Prompt --> GW["evenbeam-gateway"]
```

`session_id` is the LangGraph thread. The short-term history stays while the API process runs. A keyword rule ("my name is", "i like", ...) finds facts and saves them; the lab does not use a model to find facts.

## API

| Method and path | Function |
|---|---|
| `POST /chat` | One message of a session. The answer gives `saved_fact` and `recalled_facts`. |
| `POST /feedback` | Rate one answer: `1` (correct) or `-1` (wrong). The ratings stay in a SQLite file. |
| `POST /consistency` | Runs the scripted recall scenarios, each on a new thread. Gives the share of recall turns that name the stated fact, with its Wilson 95% interval. |
| `GET /health` | Liveness. |

## In Evenbeam

The Memory page of evenbeam-ui calls the lab through studio-core. The Workflow Studio nodes are `memory_chat` (`POST /chat`) and `memory_consistency` (`POST /consistency`).

## Run alone

```bash
pip install -e ".[dev]"
export OLLAMA_HOST=http://localhost:8080 LLM_API_KEY=<gateway key>
uvicorn memory_lab.api:app --reload --port 8006
```

All model calls go through [evenbeam-gateway](https://github.com/evenbeam/evenbeam-gateway). In the platform stack, the compose profile `lab-memory` starts the lab (`make up STACK="core ollama lab-memory"`). The API docs are at `http://localhost:8006/docs`.

## Tests

```bash
pytest -q
```

The tests use fakes for the model and the stores. They need no GPU and no model server.

## License

Evenbeam is licensed under the Apache License 2.0. Versions released before 2026-12-21 were published under the MIT License. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
