# TraceServe | Cloud-ready observable LLM API

A FastAPI service exposing a bounded document summarization endpoint with API-key authentication, request correlation, provider error handling, optional Langfuse generation traces, Docker packaging, and GitHub Actions workflows targeting AWS ECS/Fargate and ECR.

```mermaid
flowchart LR
    A[Client] --> B[FastAPI /v1/summarize]
    B --> C[Validate and authenticate]
    C --> D[Mock or OpenAI adapter]
    D --> E[Summary response]
    D --> F[Langfuse metadata trace]
    G[GitHub Actions] --> H[Docker image]
    H --> I[Amazon ECR]
    I --> J[ECS Fargate service]
```

## Run locally (Python 3.12)

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn traceserve.app:app --port 8000
```

Open http://127.0.0.1:8000/docs to try the POST endpoint. Example JSON: {"text":"This is a sample document for summarization.","max_words":20}. Use mock mode by default; it truncates words and is not semantic summarization.

Set environment variables (see .env.example; explicitly export them in your shell or configure Docker --env-file). Live calls require LLM_PROVIDER=openai, OPENAI_API_KEY and a nonempty APP_API_KEY, sent by clients in X-API-Key. Set both Langfuse keys to enable metadata-only tracing. Do not commit secrets or send private data.

```bash
python -m unittest discover -s tests -v
python benchmark.py
docker build -t traceserve .
docker run --rm -p 8000:8000 traceserve
```

## Local benchmark and tests

7/7 automated tests passed. 100 of 100 in-process mock requests returned HTTP 200 at concurrency 10. See benchmark-results.json for the actual measured local latency. These figures do not measure AWS availability, live LLM latency, real summarization quality or production throughput.

## Deploy to AWS (manual setup, not executed)

The CI workflow runs both projects' tests and builds the container. The separate manual workflow deploys TraceServe to an existing ECS service with an image tagged by commit SHA. It assumes your ECR repository, ECS/Fargate cluster, service, and task definition already exist.

1. Create an ECR repository and ECS Fargate task with a container named traceserve, port 8000, CloudWatch logs, and HTTP health check /health. Configure a service, private task networking with egress, and HTTPS load balancer as appropriate.
2. Set APP_ENV=production and obtain APP_API_KEY using AWS Secrets Manager; optionally set OPENAI_API_KEY and Langfuse keys via task secrets. Never add secret values to GitHub source or task-definition environment literals. Allow the ECS task execution role to retrieve only those secrets. For production-grade use add rate limits, WAF, budgets and monitoring.
3. Configure GitHub OIDC federation in IAM with a role restricted to this repository and main branch; grant least-privilege ECR push, ECS task-definition registration/service update and necessary iam:PassRole. Add repository variables AWS_REGION, AWS_ROLE_ARN, ECR_REPOSITORY, ECS_CLUSTER, ECS_SERVICE.
4. In GitHub Actions, manually run "Deploy TraceServe to AWS ECS" on main. The workflow retrieves the current task definition, updates the traceserve container image, registers a revision and updates the service. It waits for service stability.
5. Confirm /health, authenticated /v1/summarize and trace delivery independently. Configure billing alarms and tear down resources you no longer need; AWS and live LLM calls may incur charges.

No AWS resources have been provisioned and no public endpoint exists yet. The [GitHub Actions CI run](https://github.com/VenkatReddyKatterapalli/Python-and-AI-Projects/actions/runs/50484376474) passed both Python test jobs and the TraceServe Docker image build. Real model output and external Langfuse delivery remain unverified. The app has no distributed rate limiter, load balancer, or persistent storage included.

## Interview walkthrough

Explain why a model needs a bounded API, how request validation and auth reduce misuse, how the image makes deployment reproducible, and how a trace ID and metadata help correlate failures. Discuss the local mock success rate separately from model quality; show how you would benchmark live requests, evaluate summaries, and measure token cost.

References: [GitHub ECS deployment guide](https://docs.github.com/en/actions/how-tos/deploy/deploy-to-third-party-platforms/amazon-elastic-container-service) · [Langfuse instrumentation](https://langfuse.com/docs/observability/sdk/instrumentation)
