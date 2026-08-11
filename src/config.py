import os
from dotenv import load_dotenv


# ============================================================
# Load Environment Variables
# ============================================================

load_dotenv()


# ============================================================
# OpenAI Configuration
# ============================================================

OPENAI_API_KEY = os.getenv(
    "OPENAI_API_KEY"
)

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "gpt-4o-mini"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "text-embedding-3-small"
)


# ============================================================
# Chroma Configuration
# ============================================================

CHROMA_PERSIST_DIR = os.getenv(
    "CHROMA_PERSIST_DIR",
    "./chroma_db"
)

CHROMA_COLLECTION_NAME = os.getenv(
    "CHROMA_COLLECTION_NAME",
    "multisource_rag"
)


# ============================================================
# Chunking Configuration
# ============================================================

CHUNK_SIZE = 1000

CHUNK_OVERLAP = 200


# ============================================================
# Validation
# ============================================================

if not OPENAI_API_KEY:

    raise ValueError(
        "OPENAI_API_KEY is not set. "
        "Please add it to your .env file."
    )