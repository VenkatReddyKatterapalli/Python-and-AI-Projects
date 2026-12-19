"""Step 5: expose the RAG service behind a typed FastAPI interface."""
import logging
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from app.config import Settings
from app.documents import DocumentError
from app.rag import build_service
from app.schemas import AnswerResult, DeleteResult, IngestResult, Question

logger = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"


def create_app(settings: Settings | None = None, service_factory=build_service) -> FastAPI:
    # The injected factory lets integration tests use real Qdrant with fake models.
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        config = settings or Settings()
        app.state.settings = config
        app.state.service = service_factory(config)
        try:
            yield
        finally:
            app.state.service.close()

    app = FastAPI(
        title="DocTrace RAG",
        description="Document intelligence API: ingest, retrieve, answer, cite and evaluate.",
        version="0.1.0",
        lifespan=lifespan,
    )

    def authorize(request: Request, x_api_key: Annotated[str | None, Header()] = None):
        required = request.app.state.settings.api_key
        if required and not secrets.compare_digest(
            (x_api_key or "").encode(), required.get_secret_value().encode()
        ):
            raise HTTPException(status_code=401, detail="Invalid or missing API key.")

    def service_error(action: str, exc: Exception):
        # Avoid returning provider messages, secrets or document contents to clients.
        logger.warning("%s failed (%s)", action, type(exc).__name__)
        return HTTPException(status_code=503, detail=f"{action} unavailable. Check the service logs.")

    @app.get("/", include_in_schema=False)
    def interface():
        return FileResponse(STATIC / "index.html")

    @app.get("/health/live")
    def live():
        return {"status": "ok"}

    @app.get("/health/ready")
    def ready(request: Request):
        try:
            if request.app.state.service.ready():
                return {"status": "ready"}
        except Exception as exc:
            raise service_error("Vector store", exc) from exc
        raise HTTPException(status_code=503, detail="Vector store not ready.")

    @app.post("/v1/documents", response_model=IngestResult, dependencies=[Depends(authorize)])
    def ingest(request: Request, file: Annotated[UploadFile, File()]):
        try:
            limit = request.app.state.settings.max_upload_bytes
            # Read only up to the application limit (plus one byte to detect overflow).
            data = file.file.read(limit + 1)
            if len(data) > limit:
                raise HTTPException(status_code=413, detail="File exceeds the upload limit.")
            return request.app.state.service.ingest(data, file.filename or "")
        except DocumentError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise service_error("Document ingestion", exc) from exc
        finally:
            file.file.close()

    @app.post("/v1/query", response_model=AnswerResult, dependencies=[Depends(authorize)])
    def query(request: Request, payload: Question):
        try:
            return request.app.state.service.ask(payload)
        except Exception as exc:
            raise service_error("Question answering", exc) from exc

    @app.delete("/v1/documents/{document_id}", response_model=DeleteResult, dependencies=[Depends(authorize)])
    def delete(request: Request, document_id: str):
        if len(document_id) != 64 or any(c not in "0123456789abcdef" for c in document_id):
            raise HTTPException(status_code=422, detail="Invalid document ID.")
        try:
            return request.app.state.service.delete(document_id)
        except Exception as exc:
            raise service_error("Document deletion", exc) from exc

    return app


app = create_app()
