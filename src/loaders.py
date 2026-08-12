import os
import requests

from bs4 import BeautifulSoup

from langchain_core.documents import Document

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader
)


# ============================================================
# PDF Loader
# ============================================================

def load_pdf(file_path):

    loader = PyPDFLoader(file_path)

    documents = loader.load()

    valid_documents = []

    for doc in documents:

        # Ignore pages where no text was extracted
        if doc.page_content and doc.page_content.strip():

            doc.metadata["source"] = os.path.basename(file_path)
            doc.metadata["source_type"] = "PDF"

            valid_documents.append(doc)

    if not valid_documents:
        raise ValueError(
            "No readable text could be extracted from this PDF. "
            "The PDF may be scanned/image-based or contain no extractable text."
        )

    return valid_documents


# ============================================================
# DOCX Loader
# ============================================================

def load_docx(file_path):

    loader = Docx2txtLoader(
        file_path
    )

    documents = loader.load()

    for doc in documents:

        doc.metadata["source"] = os.path.basename(
            file_path
        )

        doc.metadata["source_type"] = "DOCX"

    return documents


# ============================================================
# TXT Loader
# ============================================================

def load_txt(file_path):

    loader = TextLoader(
        file_path,
        encoding="utf-8"
    )

    documents = loader.load()

    for doc in documents:

        doc.metadata["source"] = os.path.basename(
            file_path
        )

        doc.metadata["source_type"] = "TXT"

    return documents


# ============================================================
# URL Loader
# ============================================================

def load_url(url):

    headers = {
        "User-Agent": (
            "Mozilla/5.0 "
            "(Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 "
            "(KHTML, like Gecko) "
            "Chrome/120 Safari/537.36"
        )
    }

    response = requests.get(
        url,
        headers=headers,
        timeout=20
    )

    response.raise_for_status()

    soup = BeautifulSoup(
        response.text,
        "html.parser"
    )

    # Remove unnecessary elements
    for element in soup(
        [
            "script",
            "style",
            "noscript",
            "nav",
            "footer",
            "header"
        ]
    ):

        element.decompose()

    title = soup.title.string.strip() if soup.title else url

    text = soup.get_text(
        separator=" ",
        strip=True
    )

    if not text:

        raise ValueError(
            f"No readable text found at URL: {url}"
        )

    document = Document(
        page_content=text,
        metadata={
            "source": url,
            "source_type": "Web",
            "title": title
        }
    )

    return [document]


# ============================================================
# Multiple URLs from urls.txt
# ============================================================

def load_urls_from_file(file_path):

    documents = []

    if not os.path.exists(file_path):

        return documents

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        urls = [
            line.strip()
            for line in file
            if line.strip()
        ]

    for url in urls:

        try:

            url_docs = load_url(
                url
            )

            documents.extend(
                url_docs
            )

        except Exception as e:

            print(
                f"Could not load URL {url}: {e}"
            )

    return documents


# ============================================================
# Load all local documents
# ============================================================

def load_all_documents(
    data_directory="./data"
):

    documents = []

    # --------------------------------------------------------
    # PDF
    # --------------------------------------------------------

    pdf_directory = os.path.join(
        data_directory,
        "pdf"
    )

    if os.path.exists(pdf_directory):

        for file_name in os.listdir(
            pdf_directory
        ):

            if file_name.lower().endswith(
                ".pdf"
            ):

                file_path = os.path.join(
                    pdf_directory,
                    file_name
                )

                documents.extend(
                    load_pdf(file_path)
                )

    # --------------------------------------------------------
    # DOCX
    # --------------------------------------------------------

    docs_directory = os.path.join(
        data_directory,
        "docs"
    )

    if os.path.exists(docs_directory):

        for file_name in os.listdir(
            docs_directory
        ):

            if file_name.lower().endswith(
                ".docx"
            ):

                file_path = os.path.join(
                    docs_directory,
                    file_name
                )

                documents.extend(
                    load_docx(file_path)
                )

    # --------------------------------------------------------
    # TXT
    # --------------------------------------------------------

    txt_directory = os.path.join(
        data_directory,
        "txt"
    )

    if os.path.exists(txt_directory):

        for file_name in os.listdir(
            txt_directory
        ):

            if file_name.lower().endswith(
                ".txt"
            ):

                file_path = os.path.join(
                    txt_directory,
                    file_name
                )

                documents.extend(
                    load_txt(file_path)
                )

    return documents