from src.loaders import (
    load_all_documents,
    load_urls_from_file
)

from src.chunking import (
    split_documents
)

from src.vectorstore import (
    create_vectorstore
)


def main():

    print("=" * 60)
    print("MULTI-SOURCE RAG INGESTION")
    print("=" * 60)


    # --------------------------------------------------------
    # Load local documents
    # --------------------------------------------------------

    print(
        "\n[1] Loading local documents..."
    )

    documents = load_all_documents(
        "./data"
    )

    print(
        f"Local documents loaded: {len(documents)}"
    )


    # --------------------------------------------------------
    # Load URLs
    # --------------------------------------------------------

    print(
        "\n[2] Loading URLs..."
    )

    url_documents = load_urls_from_file(
        "./data/web/urls.txt"
    )

    print(
        f"Web documents loaded: {len(url_documents)}"
    )


    documents.extend(
        url_documents
    )


    # --------------------------------------------------------
    # Chunk documents
    # --------------------------------------------------------

    print(
        "\n[3] Creating chunks..."
    )

    chunks = split_documents(
        documents
    )

    print(
        f"Total chunks: {len(chunks)}"
    )


    # --------------------------------------------------------
    # Create/update Chroma
    # --------------------------------------------------------

    print(
        "\n[4] Updating Chroma database..."
    )

    create_vectorstore(
        chunks
    )


    print(
        "\n" + "=" * 60
    )

    print(
        "INGESTION COMPLETED SUCCESSFULLY"
    )

    print(
        "=" * 60
    )


if __name__ == "__main__":

    main()