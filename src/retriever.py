from src.vectorstore import (
    load_vectorstore
)


def get_retriever(
    k=5
):

    vectorstore = load_vectorstore()

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": k
        }
    )

    return retriever