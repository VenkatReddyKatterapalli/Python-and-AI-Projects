# OpsPilot | Human-reviewed multi-agent support workflow

A portfolio prototype that turns a customer support ticket into a policy-grounded draft. Specialist nodes share state in LangGraph; a real local MCP tool supplies the policy, and a human must approve the draft before it is marked ready.

```mermaid
flowchart LR
    A[Support ticket] --> B[Triage agent]
    B --> C[Policy research agent]
    C <--> M[MCP policy server]
    C --> D[Draft agent]
    D --> E{Human review interrupt}
    E -->|Approve| F[Approved draft]
    E -->|Reject| G[Rejected draft]
```

## Quick start (Python 3.12)

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m opspilot.cli "My invoice has a duplicate charge"
python -m unittest discover -s tests -v
python evaluate.py
```

Default mode is deterministic and free; it exercises actual LangGraph checkpoints and MCP stdio calls in the integration tests. For live model calls, set OPENAI_API_KEY in your terminal environment, optionally OPENAI_MODEL, and pass --provider openai. The ticket goes to the configured external model; use synthetic data only.

## Verified local results

- 5/5 unit and integration tests passed, including a real MCP roundtrip, pause/resume, fail-closed decisions and isolated workflow threads.
- 40/40 synthetic routing cases matched their expected label, and 40/40 paused for human review before approval or rejection.
- The 100% figure is a small regression benchmark of a deterministic classifier using keyword-based examples and a policy stub. It is not measured LLM accuracy, customer satisfaction or a production result.
- See benchmark-results.json and evaluate.py to reproduce.

## Design and interview walkthrough

1. **Problem:** support teams want faster policy-based drafting without automated actions.
2. **Triage:** categorize a ticket using a rule baseline or optional LLM, validating the returned category.
3. **Research:** use a read-only MCP tool to fetch the policy. The tool boundary is separate from workflow orchestration.
4. **Draft:** construct a draft from the policy; the LLM path treats ticket text as untrusted data.
5. **Review:** LangGraph saves state while interrupted; resume with a Boolean decision. The application never sends a message automatically.
6. **Validation:** explain how synthetic regressions and integration tests were measured, then add representative human-annotated tickets and assess bias, hallucinations, and safety before live rollout.

Trade-offs: InMemorySaver is intentionally ephemeral; production would need durable checkpoints, authenticated reviewer identities, role-based access, human evaluation, secrets management, and audit storage. Optional live OpenAI calls were not tested here. Policies are fictitious.

References: [LangGraph](https://docs.langchain.com/oss/python/langgraph/interrupts) · [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk)
