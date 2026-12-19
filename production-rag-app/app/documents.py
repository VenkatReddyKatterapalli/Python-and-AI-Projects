"""Step 1 and 2: validate input, extract page text, and make overlapping chunks."""
import hashlib
import io
import re
import uuid
from pathlib import PurePosixPath

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import Settings


class DocumentError(ValueError):
    """A document is invalid, unsupported, empty, or too large."""


def clean_filename(filename: str) -> str:
    # Treat both Windows and Unix separators as path separators; keep only a label.
    name = PurePosixPath(filename.replace("\\", "/")).name
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
    if not name or len(name) > 180:
        raise DocumentError("Invalid filename (maximum 180 characters).")
    return name


def extract_pages(data: bytes, filename: str, settings: Settings) -> list[tuple[int | None, str]]:
    if not data:
        raise DocumentError("The uploaded document is empty.")
    if len(data) > settings.max_upload_bytes:
        raise DocumentError("The uploaded file exceeds the size limit.")
    suffix = PurePosixPath(filename).suffix.lower()
    if suffix in {".txt", ".md"}:
        try:
            pages = [(None, data.decode("utf-8-sig"))]
        except UnicodeDecodeError as exc:
            raise DocumentError("Text files must use UTF-8 encoding.") from exc
    elif suffix == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                raise DocumentError("Encrypted PDFs are not supported.")
            if len(reader.pages) > settings.max_pages:
                raise DocumentError("The PDF exceeds the page limit.")
            pages = []
            extracted_chars = 0
            for index, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                extracted_chars += len(text)
                if extracted_chars > settings.max_chars:
                    raise DocumentError("Extracted text exceeds the character limit.")
                pages.append((index, text))
        except DocumentError:
            raise
        except Exception as exc:
            raise DocumentError("The PDF could not be parsed.") from exc
    else:
        raise DocumentError("Supported formats are PDF, TXT and Markdown (.md).")

    cleaned = [(page, text.replace("\x00", "").strip()) for page, text in pages if text.strip()]
    if sum(len(text) for _, text in cleaned) > settings.max_chars:
        raise DocumentError("Extracted text exceeds the character limit.")
    if not cleaned:
        raise DocumentError("No text was extracted. Scanned PDFs require OCR first.")
    return cleaned


def build_chunks(data: bytes, original_filename: str, settings: Settings):
    filename = clean_filename(original_filename)
    # Filename + bytes gives a reproducible document ID without exposing any content.
    document_id = hashlib.sha256(filename.encode() + b"\x00" + data).hexdigest()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks: list[Document] = []
    ids: list[str] = []
    for page, text in extract_pages(data, filename, settings):
        for piece in splitter.split_text(text):
            chunk_index = len(chunks)
            chunks.append(
                Document(
                    page_content=piece,
                    metadata={
                        "document_id": document_id,
                        "filename": filename,
                        "page": page,
                        "chunk": chunk_index,
                    },
                )
            )
            ids.append(str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{chunk_index}")))
            if len(chunks) > settings.max_chunks:
                raise DocumentError("Document contains too many chunks.")
    if not chunks:
        raise DocumentError("Document contained no usable chunks.")
    return document_id, filename, chunks, ids
