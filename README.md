# Python & AI Engineering Projects

Practical implementations by **Venkat Reddy**, spanning retrieval-augmented generation, agent orchestration, observable LLM services and machine learning.

[Interactive portfolio](https://venkatreddykatterapalli.github.io/VenkatReddyKatterapalli/) · [GitHub profile](https://github.com/VenkatReddyKatterapalli) · [LinkedIn](https://www.linkedin.com/in/venkatkatterapalli)

## Project index

| Project | Stack | Reproducible evidence |
| :--- | :--- | :--- |
| [DocTrace — Production-Style RAG](production-rag-app/) | FastAPI, LangChain, Qdrant, OpenAI/Ollama, RAGAS | 20/20 offline integration tests; 10-question evaluation set |
| [OpsPilot — Human-Reviewed Multi-Agent AI](multi-agent-ai-system/) | LangGraph, MCP, tool calling, human review | 5/5 tests; 40/40 synthetic mock workflow cases |
| [TraceServe — Cloud-Ready LLM API](cloud-llm-application/) | FastAPI, Docker, GitHub Actions, AWS ECS, Langfuse | 7/7 tests; 100/100 local mock HTTP 200 responses; CI Docker build passed |
| [Search Query Anomaly Detection](search-queries-anomaly-detection/) | Python, Pandas, Isolation Forest, Plotly | 1,000 queries analysed; 10 model flags at 1% contamination |

## Run and evaluate

Each project has its own README and dependencies. Start with:

- **DocTrace**: [Setup / architecture / tests](production-rag-app/README.md) · [Learning guide](production-rag-app/LEARNING_GUIDE.md)
- **OpsPilot**: [Setup / policies / integration tests](multi-agent-ai-system/README.md) · [Synthetic benchmark](multi-agent-ai-system/benchmark-results.json)
- **TraceServe**: [Setup / Docker / deployment guide](cloud-llm-application/README.md) · [Local benchmark](cloud-llm-application/benchmark-results.json)
- **Anomaly detection**: [Notebook and dataset walkthrough](search-queries-anomaly-detection/README.md)

[Verified GitHub Actions run](https://github.com/VenkatReddyKatterapalli/Python-and-AI-Projects/actions/runs/50484376474): both OpsPilot and TraceServe test jobs and the TraceServe container build succeeded.

## Evidence and limitations

- Offline, deterministic and mock results test implementation behavior, not live model accuracy.
- DocTrace includes optional RAGAS judges; no live judge score is claimed.
- OpsPilot's 40 scenarios are a small synthetic rule-based benchmark with human review, not production customer outcomes.
- TraceServe's 100 mock requests were in-process at concurrency 10. AWS ECS is configured but not deployed. Live provider and external Langfuse delivery remain unverified.
- The anomaly-detection flags use an assumed 1% contamination setting, not ground-truth accuracy.
- Set credentials only in local environment configuration. Do not commit real secrets or use sensitive data in demos.
