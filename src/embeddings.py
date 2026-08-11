from langchain_openai import OpenAIEmbeddings

from src.config import (
    OPENAI_API_KEY,
    EMBEDDING_MODEL
)


def get_embeddings():

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=OPENAI_API_KEY
    )

    return embeddings