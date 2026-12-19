"""Step 3: make a Qdrant vector index and retrieve relevant passages."""
import hashlib
import json
import time

from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from app.config import Settings


def collection_name(settings: Settings) -> str:
    # Namespacing avoids mixing embeddings from different models or chunk settings.
    fingerprint = json.dumps(
        [settings.provider, settings.embedding_model, settings.chunk_size, settings.chunk_overlap]
    )
    digest = hashlib.sha256(fingerprint.encode()).hexdigest()[:12]
    return f"{settings.collection_prefix}_{digest}"


def document_filter(document_id: str) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.document_id",
                match=models.MatchValue(value=document_id),
            )
        ]
    )


def create_store(settings: Settings, embeddings, client: QdrantClient | None = None):
    """Find the actual embedding dimension, then create a cosine-similarity collection."""
    name = collection_name(settings)
    client = client or (
        QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None,
            timeout=15,
        )
        if settings.qdrant_url
        else QdrantClient(path=settings.qdrant_path)
    )

    try:
        dimension = len(embeddings.embed_query("embedding dimension check"))
        # Compose may start the application just before Qdrant is accepting requests.
        for attempt in range(5):
            try:
                exists = client.collection_exists(collection_name=name)
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2)

        if not exists:
            client.create_collection(
                collection_name=name,
                vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
            )

        info = client.get_collection(collection_name=name)
        vectors = info.config.params.vectors
        if not isinstance(vectors, models.VectorParams) or vectors.size != dimension or vectors.distance != models.Distance.COSINE:
            raise RuntimeError("Collection vector configuration differs from the configured embedding model.")

        # LangChain stores the content and metadata in Qdrant payloads.
        store = QdrantVectorStore(
            client=client,
            collection_name=name,
            embedding=embeddings,
            distance=models.Distance.COSINE,
            validate_embeddings=False,
            validate_collection_config=False,
        )
        return client, store
    except Exception:
        client.close()
        raise
