# DocTrace — Production-Style RAG Application

A practical AI engineering portfolio project by **Venkat Reddy**. DocTrace turns documents into a searchable knowledge base and answers questions using evidence from those documents.

> **Status:** Working implementation with offline integration tests. Live model calls, a deployed cloud service, and RAGAS judge scores are not claimed until they are run with actual provider credentials. This is a single-user portfolio application, not a security-audited enterprise service.

## What it demonstrates

- **Document ingestion:** PDF, Markdown, and UTF-8 text; PDF page attribution.
- **Chunking and embeddings:** LangChain recursive splitting, OpenAI or Ollama embeddings.
- **Vector retrieval:** Qdrant cosine search, deterministic IDs, document filters, idempotent upsert and deletion.
- **Grounded generation:** structured response validation, source citations, configurable retrieval score threshold, refusal when evidence is unavailable.
- **API and UI:** FastAPI, Swagger UI, file upload, question form, source passages and observed latency.
- **Evaluation:** 10 synthetic questions with reference answers and expected sources; RAGAS faithfulness, answer relevancy, context precision and context recall; observed latency and abstention.
- **Engineering practices:** typed configuration, API-key support, sanitized errors, tests, Docker and Compose configuration.

## Architecture

```mermaid
flowchart LR
    U[User / Browser] --> A[FastAPI]
    A --> P[Extract pages and validate file]
    P --> C[LangChain recursive chunks]
    C --> E[Embedding provider]
    E --> Q[(Qdrant vector collection)]
    A --> QE[Embed question]
    QE --> Q
    Q --> R[Top-k cosine retrieval]
    R --> L[LLM structured answer]
    L --> V[Validate citation IDs]
    V --> U
    A --> T[Evaluation dataset]
    T --> M[RAGAS / observed metrics]
```

The ingestion pipeline converts a document into vectors and saves metadata. The query pipeline searches those vectors, passes matching passages to a language model, and returns the answer with source metadata. It is retrieval-augmented generation, not model training.

## 1. Set up your environment (Windows, VS Code, or Jupyter)

Use Python 3.11 or 3.12. The project was tested with Python 3.12.16. Avoid using a fresh/pre-release Python version if dependencies do not support it.

Clone the repository and move into this folder:

```powershell
git clone https://github.com/VenkatReddyKatterapalli/Python-and-AI-Projects.git
cd Python-and-AI-Projects\production-rag-app
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

If using Anaconda, an alternative is `conda create -n doctrace python=3.12` followed by `conda activate doctrace`. Then install the requirements. Select the same interpreter in VS Code/Antigravity.

macOS/Linux equivalent:

```bash
git clone https://github.com/VenkatReddyKatterapalli/Python-and-AI-Projects.git
cd Python-and-AI-Projects/production-rag-app
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
cp .env.example .env
```

## 2. Configure a model provider

Both providers implement the same LangChain interfaces. Choose one:

### OpenAI API (default)

Edit your **local** `.env`:

```dotenv
PROVIDER=openai
OPENAI_API_KEY=your_own_key_here
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
QDRANT_URL=
```

Create your own API key in your OpenAI developer account. API requests can incur charges; an ordinary ChatGPT subscription does not automatically provide API usage. Do not put real keys in source code, screenshots, notebooks or Git.

### Ollama (local alternative)

Install Ollama and download compatible chat and embedding models:

```powershell
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

Edit `.env`:

```dotenv
PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_CHAT_MODEL=llama3.2:3b
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
QDRANT_URL=
```

Ollama must be running. Local models need sufficient memory and disk space; smaller models can fail to generate reliable structured responses. Choose another model in `.env` if needed. No cloud model API key is needed for the app in Ollama mode.

## 3. Choose a vector database mode

With `QDRANT_URL=` empty, the app uses real embedded Qdrant on disk in `qdrant_data/`. This requires no Docker installation and is suitable for learning and single-process development.

For a separate Qdrant server, run:

```powershell
docker compose up -d qdrant
```

Set `QDRANT_URL=http://localhost:6333` in `.env`. The Qdrant collection name contains a fingerprint of your chosen embedding provider, embedding model and chunk settings to avoid mixing incompatible vectors. Re-ingest the samples after changing those settings.

## 4. Run the application

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** for the document Q&A interface or **http://127.0.0.1:8000/docs** for interactive Swagger documentation.

The app probes the embedding model on startup to obtain its vector size; a valid provider must therefore be running even before the first upload.

For a full Docker demo using OpenAI, run:

```powershell
docker compose up --build
```

For Ollama running on the host, set `OLLAMA_BASE_URL=http://host.docker.internal:11434` in `.env` before building the Docker demo. The host must permit container access to Ollama. This Compose configuration binds public ports to loopback and is not a public cloud deployment.

## 5. Index the sample dataset and ask questions

Three fictional company policy documents are included in `sample_data/`; no personal information is required. In the interface, upload `people_policy.md`. Ask:

- How many annual leave days are provided?
- What is the learning allowance?
- What is the company's CEO's birthday? (There is no evidence, so a good system should abstain.)

The API supports document scoping, so after uploading a new file, clear the document ID field if you want to search all the indexed documents.

Use Swagger's **Try it out** or a second PowerShell terminal:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/v1/documents" -F "file=@sample_data/people_policy.md"
$body = @{ question = "What is the annual leave policy?"; top_k = 4 } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/query" -Method Post -ContentType "application/json" -Body $body
```

If you set `API_KEY`, include an `X-API-Key` header on ingest, query and delete requests. Example: `-H "X-API-Key: YOUR_LOCAL_KEY"` for curl.

### API surface

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | User interface |
| GET | /docs | OpenAPI / Swagger |
| GET | /health/live | Process liveness |
| GET | /health/ready | Qdrant collection readiness |
| POST | /v1/documents | Upload, split, embed, index |
| POST | /v1/query | Retrieve and generate cited answer |
| DELETE | /v1/documents/{document_id} | Delete all chunks belonging to that document |

Example query body:

```json
{
  "question": "How long are application access logs retained?",
  "top_k": 4
}
```

Response fields: `status` (answered or insufficient_context), `answer`, `sources` (citation IDs, filename, page, chunk, cosine score and text), `retrieved_contexts`, and observed `latency_ms`. Exact answers, citations, scores and timing vary with models and documents.

## 6. Evaluate your RAG system

The dataset includes 8 answerable questions and 2 intentionally unanswered questions. In a separate terminal while the app is running:

```powershell
python scripts/evaluate.py --ingest-samples
```

This uploads all three sample documents and records real responses, latency, expected source citation rate, answerable response rate and unanswerable abstention rate. Results are saved locally at `evaluation_results/report.json` (ignored by Git).

For optional RAGAS metrics:

```powershell
python -m pip install -r requirements-eval.txt
python scripts/evaluate.py --ingest-samples --judge
```

The RAGAS judge uses OpenAI by default (set `OPENAI_API_KEY` or a separate `RAGAS_OPENAI_API_KEY`) even when the app is running Ollama locally. Judge requests are billed separately. Run on the synthetic dataset only; the judge receives passages and responses. Use the unjudged command if you don't want paid evaluation calls.

| Metric | What it tells you |
|---|---|
| Faithfulness | Whether generated claims agree with retrieved passages |
| Answer relevancy | How directly the answer addresses the question |
| Context precision | Whether relevant passages appear early in retrieval |
| Context recall | Whether retrieved evidence covers the reference answer |
| Expected source citation rate | Whether the answerable question cited its expected file |
| Unanswerable abstention rate | How often the application refuses deliberately unsupported questions |

Missing or skipped judge scores remain null; the report includes scored-question counts. Do not compare means without checking coverage. A citation ID can be valid even when the claim is unsupported; faithfulness and human review are still necessary.

## 7. Run automated tests without any API key

```powershell
python -m pytest -q
```

The tests use real LangChain document splitting and a real embedded in-memory Qdrant index. They replace the embedding provider and language model with deterministic offline test doubles. This verifies the application logic, API contract and integration without needing model credentials, not live LLM quality.

The project passed **20 integration tests** locally at initial implementation, including upload, indexing, duplicate re-upload, retrieval, valid and invalid citations, refusal, filtering, deletion, validation and authorization. See the tests folder for details.

## Learning path

Read [LEARNING_GUIDE.md](LEARNING_GUIDE.md) for explanations, code walkthroughs and exercises. For practice in Jupyter, follow [walkthrough.ipynb](walkthrough.ipynb) from this working directory.

```text
production-rag-app/
├── app/
│   ├── config.py           # Validated environment configuration
│   ├── documents.py        # PDF/text extraction and chunking
│   ├── retrieval.py        # Qdrant initialization and document filtering
│   ├── rag.py              # Retrieval, prompt, structured answer validation
│   ├── schemas.py          # Pydantic API contracts
│   ├── main.py             # FastAPI routes and application startup
│   └── static/index.html   # Responsive document Q&A interface
├── scripts/evaluate.py     # Benchmark and optional RAGAS judges
├── sample_data/            # Synthetic documents and labeled questions
├── tests/test_app.py       # Offline integration tests
├── walkthrough.ipynb       # Step-by-step Jupyter notebook
├── LEARNING_GUIDE.md       # Detailed explanation and exercises
├── Dockerfile
├── compose.yaml
└── requirements*.txt
```

## Limitations and next steps

- Single shared knowledge base. API key access is not per-user authentication; do not use this for multi-tenant or sensitive production data.
- Use a reverse proxy with HTTPS, request limits, rate limits, authentication, isolated Qdrant networking and a real secrets manager before public deployment. The app limits file reads but multipart parsing occurs before the route; enforce HTTP body limits at the proxy too. PDFs are not sandboxed for hostile input.
- No OCR for scanned PDF pages; pre-process images first. Document context cannot be trusted as instructions. A defensive prompt and citation ID checks reduce risk but do not eliminate prompt injection or hallucination.
- Embedded Qdrant is for one process. Use a separate server for concurrent worker deployments, persistence, access controls and backups. Changing model/chunk settings creates a new collection.
- Latency numbers are observed per request; real performance and cost depend on the model, document size and infrastructure. No live RAGAS scores or cloud deployment have been claimed.
- Future enhancements: per-user collections, hybrid dense/sparse retrieval, robust reranking, async ingest jobs, OCR, streaming responses, CI/CD, and model monitoring.

## References

- [FastAPI file uploads](https://fastapi.tiangolo.com/tutorial/request-files/)
- [LangChain vector stores](https://docs.langchain.com/oss/python/integrations/vectorstores)
- [LangChain OpenAI chat model](https://docs.langchain.com/oss/python/integrations/chat/openai)
- [Qdrant quickstart](https://qdrant.tech/documentation/quickstart/)
- [RAGAS evaluation metrics](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/)
