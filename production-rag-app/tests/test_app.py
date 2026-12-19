"""Offline integration tests: real LangChain splitter + embedded Qdrant + FastAPI."""
import hashlib
import json
import math
import re
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from pydantic import SecretStr
from qdrant_client import QdrantClient

from app.config import Settings
from app.main import create_app
from app.rag import ABSTENTION, RagService
from app.retrieval import create_store
from app.schemas import AnswerDraft


class TestEmbeddings(Embeddings):
    """Hashed bag-of-words vectors, deterministic and free, NOT a production model."""
    __test__ = False

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * 256
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            bucket = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % 256
            vector[bucket] += 1.0
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


class TestAnswerModel:
    """Returns the first actual passage; exercises response validation without an LLM."""
    __test__ = False

    def __init__(self):
        self.calls = 0
        self.invalid = False
        self.refuse = False

    def invoke(self, messages):
        self.calls += 1
        first = json.loads(messages[-1].content)["evidence"][0]
        return AnswerDraft(
            can_answer=not self.refuse,
            answer=first["text"],
            citation_ids=["invented"] if self.invalid else [first["id"]],
        )


@pytest.fixture
def api():
    config = Settings(
        _env_file=None, qdrant_url="", api_key=SecretStr("test-only"),
        chunk_size=200, chunk_overlap=35, min_score=0.23, max_upload_bytes=1024,
    )
    model = TestAnswerModel()

    def factory(settings):
        client, store = create_store(settings, TestEmbeddings(), QdrantClient(":memory:"))
        return RagService(settings, client, store, model)

    with TestClient(create_app(config, factory)) as client:
        yield SimpleNamespace(client=client, model=model, headers={"X-API-Key": "test-only"}, config=config)


def upload(api, name="policy.txt", content=b"Annual leave policy: employees receive twenty paid leave days."):
    return api.client.post("/v1/documents", files={"file": (name, content)}, headers=api.headers)


def ask(api, question, **extra):
    return api.client.post("/v1/query", json={"question": question, **extra}, headers=api.headers)


def test_health(api):
    assert api.client.get("/health/live").json()["status"] == "ok"
    assert api.client.get("/health/ready").json()["status"] == "ready"
    assert api.client.get("/").status_code == 200


def test_ingestion_retrieval_and_citations(api):
    result = upload(api)
    assert result.status_code == 200
    assert result.json()["chunks_indexed"] == 1
    answer = ask(api, "annual leave policy employees")
    assert answer.status_code == 200
    content = answer.json()
    assert content["status"] == "answered"
    assert content["sources"][0]["filename"] == "policy.txt"
    assert "twenty paid leave days" in content["answer"]
    assert content["retrieved_contexts"]


def test_duplicate_upload_no_duplicate_vectors(api):
    a = upload(api).json()
    b = upload(api).json()
    assert a["document_id"] == b["document_id"]
    store = api.client.app.state.service.store
    assert store.client.count(collection_name=store.collection_name, exact=True).count == 1


def test_no_documents_abstains_without_model_call(api):
    result = ask(api, "what is the moon made of").json()
    assert result["status"] == "insufficient_context"
    assert result["answer"] == ABSTENTION
    assert api.model.calls == 0


def test_unrelated_query_abstains(api):
    upload(api)
    result = ask(api, "xylophone quasar zirconium").json()
    assert result["status"] == "insufficient_context"
    assert api.model.calls == 0


def test_invalid_citation_abstains(api):
    upload(api)
    api.model.invalid = True
    result = ask(api, "annual leave policy employees").json()
    assert result["status"] == "insufficient_context"
    assert result["sources"] == []


def test_model_declines_answer(api):
    upload(api)
    api.model.refuse = True
    assert ask(api, "annual leave policy employees").json()["status"] == "insufficient_context"


def test_filter_by_document_id(api):
    a = upload(api).json()
    b = upload(api, "other.txt", b"Annual leave policy: contractors receive no annual leave.").json()
    answer = ask(api, "annual leave policy", document_id=a["document_id"]).json()
    assert answer["status"] == "answered"
    assert all(s["document_id"] == a["document_id"] for s in answer["sources"])
    assert a["document_id"] != b["document_id"]


def test_delete_removes_document(api):
    document = upload(api).json()
    result = api.client.delete(f"/v1/documents/{document['document_id']}", headers=api.headers)
    assert result.status_code == 200
    assert result.json()["deleted_chunks"] == 1
    assert ask(api, "annual leave policy employees").json()["status"] == "insufficient_context"


@pytest.mark.parametrize(("name", "data"), [
    ("bad.exe", b"not a text document"),
    ("empty.md", b" "),
    ("bad.pdf", b"not a pdf"),
    ("invalid.txt", b"\xff\xfe\xff"),
])
def test_invalid_inputs(api, name, data):
    assert upload(api, name, data).status_code == 400


def test_upload_limit(api):
    assert upload(api, "big.txt", b"x" * 1025).status_code == 413


def test_auth_required(api):
    assert api.client.post("/v1/query", json={"question": "test question"}).status_code == 401


def test_query_validation(api):
    assert ask(api, "  ").status_code == 422
    assert ask(api, "hello", top_k=99).status_code == 422


def test_chunk_overlap_and_metadata(api):
    from app.documents import build_chunks

    contents = ("A useful sentence about project governance. " * 12).encode()
    _, filename, chunks, ids = build_chunks(contents, "handbook.md", api.config)
    assert len(chunks) > 1
    assert all(len(x.page_content) <= api.config.chunk_size for x in chunks)
    assert filename == "handbook.md"
    assert all(x.metadata["filename"] == filename for x in chunks)
    assert len(set(ids)) == len(ids)


def test_pdf_page_metadata(api):
    """Build a small real text PDF using pypdf without an external fixture."""
    import io
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
    })
    content = DecodedStreamObject()
    content.set_data(b"BT /F1 12 Tf 50 700 Td (Employee leave policy annual leave) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(content)
    stream = io.BytesIO()
    writer.write(stream)
    assert upload(api, "handbook.pdf", stream.getvalue()).status_code == 200
    response = ask(api, "employee leave policy").json()
    assert response["status"] == "answered"
    assert response["sources"][0]["page"] == 1
    assert response["sources"][0]["filename"] == "handbook.pdf"


def test_production_requires_key_and_separate_vector_db():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings(_env_file=None, environment="production", api_key=None, qdrant_url="")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, environment="production", api_key=SecretStr("x" * 32), qdrant_url="")
    config = Settings(
        _env_file=None, environment="production", api_key=SecretStr("x" * 32),
        qdrant_url="http://qdrant:6333",
    )
    assert config.environment == "production"


def test_collection_fingerprint_changes_with_embedding_or_chunk_size():
    from app.retrieval import collection_name

    base = Settings(_env_file=None)
    other = Settings(_env_file=None, provider="ollama")
    different_chunk_size = Settings(_env_file=None, chunk_size=600)
    assert len({collection_name(base), collection_name(other), collection_name(different_chunk_size)}) == 3
