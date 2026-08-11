import os
import hashlib

from langchain_chroma import Chroma

from src.config import (
    CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION_NAME
)

from src.embeddings import get_embeddings


# ============================================================
# Get Chroma Vector Store
# ============================================================

def get_vectorstore():

    embeddings = get_embeddings()

    vectorstore = Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embeddings
    )

    return vectorstore


# ============================================================
# Create / Update Vector Store
# ============================================================

def create_vectorstore(
    documents
):

    if not documents:

        raise ValueError(
            "No documents provided for vector database."
        )

    os.makedirs(
        CHROMA_PERSIST_DIR,
        exist_ok=True
    )

    vectorstore = get_vectorstore()

    ids = []

    for document in documents:

        source = document.metadata.get(
            "source",
            "unknown"
        )

        content_hash = hashlib.sha256(
            document.page_content.encode(
                "utf-8"
            )
        ).hexdigest()

        document_id = (
            f"{source}_{content_hash}"
        )

        # Chroma IDs cannot contain certain characters
        document_id = hashlib.sha256(
            document_id.encode("utf-8")
        ).hexdigest()

        ids.append(
            document_id
        )

    vectorstore.add_documents(
        documents=documents,
        ids=ids
    )

    return vectorstore


# ============================================================
# Load Existing Vector Store
# ============================================================

def load_vectorstore():

    if not os.path.exists(
        CHROMA_PERSIST_DIR
    ):

        raise FileNotFoundError(
            "Chroma database does not exist. "
            "Please ingest documents first."
        )

    return get_vectorstore()