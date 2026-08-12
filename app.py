import os
import tempfile

import streamlit as st

from src.loaders import (
    load_pdf,
    load_docx,
    load_txt,
    load_url
)

from src.chunking import (
    split_documents
)

from src.vectorstore import (
    create_vectorstore
)

from src.rag_pipeline import (
    ask_question
)


# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="Multi-Source RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)


# ============================================================
# Custom CSS
# ============================================================

st.markdown(
    """
    <style>

    /* ==============================
       MAIN APP
       ============================== */

    .stApp {
        background-color: #0E1117;
        color: #FFFFFF;
    }


    /* ==============================
       SIDEBAR
       ============================== */

    section[data-testid="stSidebar"] {
        background-color: #161A23;
        border-right: 1px solid #2A2F3A;
    }


    /* Sidebar text */

    section[data-testid="stSidebar"] * {
        color: #E5E7EB;
    }


    /* ==============================
       MAIN TITLE
       ============================== */

    .main-title {
        font-size: 38px;
        font-weight: 700;
        color: #FFFFFF;
        margin-bottom: 8px;
    }


    /* ==============================
       SUBTITLE
       ============================== */

    .subtitle {
        font-size: 15px;
        color: #9CA3AF;
        margin-bottom: 35px;
    }


    /* ==============================
       SIDEBAR HEADINGS
       ============================== */

    .sidebar-heading {
        font-size: 18px;
        font-weight: 700;
        color: #FFFFFF;
        margin-bottom: 8px;
    }


    .sidebar-text {
        font-size: 13px;
        color: #9CA3AF;
        margin-bottom: 10px;
    }


    /* ==============================
       BUTTONS
       ============================== */

    .stButton > button {
        width: 100%;
        border-radius: 8px;
        border: 1px solid #3B4252;
        background-color: #242938;
        color: #FFFFFF;
        font-weight: 600;
    }


    .stButton > button:hover {
        border-color: #6C63FF;
        color: #FFFFFF;
    }


    /* ==============================
       CHAT INPUT
       ============================== */

    div[data-testid="stChatInput"] {
        background-color: #1E2230;
        border-radius: 12px;
    }


    /* ==============================
       FILE UPLOADER
       ============================== */

    section[data-testid="stFileUploader"] {
        background-color: #1E2230;
        border-radius: 10px;
        padding: 10px;
    }


    /* ==============================
       TEXT AREA
       ============================== */

    textarea {
        background-color: #1E2230 !important;
        color: #FFFFFF !important;
        border-radius: 8px !important;
    }


    /* ==============================
       CHAT MESSAGES
       ============================== */

    div[data-testid="stChatMessage"] {
        background-color: #161A23;
        border-radius: 10px;
        padding: 10px;
        margin-bottom: 10px;
    }


    /* ==============================
       DIVIDERS
       ============================== */

    hr {
        border-color: #2A2F3A;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# Session State
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ============================================================
# Sidebar
# ============================================================

with st.sidebar:

    # --------------------------------------------------------
    # Upload Documents
    # --------------------------------------------------------

    st.markdown(
        '<div class="sidebar-heading">'
        '📄 Upload Documents'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-text">'
        'Upload your documents'
        '</div>',
        unsafe_allow_html=True
    )

    uploaded_files = st.file_uploader(
        "Upload",
        type=[
            "pdf",
            "docx",
            "txt"
        ],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    st.caption(
        "PDF, DOCX, TXT"
    )


    # --------------------------------------------------------
    # Process Uploaded Documents
    # --------------------------------------------------------

    if st.button(
        "📥 Process Documents",
        use_container_width=True
    ):

        if not uploaded_files:

            st.warning(
                "Please upload at least one document."
            )

        else:

            all_documents = []

            progress = st.progress(0)

            status = st.empty()

            successfully_processed = 0


            # =================================================
            # Process Each Uploaded File
            # =================================================

            for index, uploaded_file in enumerate(
                uploaded_files
            ):

                status.write(
                    f"Processing: {uploaded_file.name}"
                )

                file_extension = os.path.splitext(
                    uploaded_file.name
                )[1].lower()


                # ------------------------------------------------
                # Save uploaded file temporarily
                # ------------------------------------------------

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=file_extension
                ) as temp_file:

                    temp_file.write(
                        uploaded_file.getbuffer()
                    )

                    temp_path = temp_file.name


                try:

                    # =================================================
                    # PDF
                    # =================================================

                    if file_extension == ".pdf":

                        try:

                            documents = load_pdf(
                                temp_path
                            )

                        except Exception as e:

                            st.error(
                                f"Could not process PDF "
                                f"'{uploaded_file.name}': {e}"
                            )

                            documents = []


                    # =================================================
                    # DOCX
                    # =================================================

                    elif file_extension == ".docx":

                        try:

                            documents = load_docx(
                                temp_path
                            )

                        except Exception as e:

                            st.error(
                                f"Could not process DOCX "
                                f"'{uploaded_file.name}': {e}"
                            )

                            documents = []


                    # =================================================
                    # TXT
                    # =================================================

                    elif file_extension == ".txt":

                        try:

                            documents = load_txt(
                                temp_path
                            )

                        except Exception as e:

                            st.error(
                                f"Could not process TXT "
                                f"'{uploaded_file.name}': {e}"
                            )

                            documents = []


                    else:

                        documents = []

                        st.warning(
                            f"Unsupported file type: "
                            f"{uploaded_file.name}"
                        )


                    # =================================================
                    # Validate Extracted Documents
                    # =================================================

                    valid_documents = []

                    for document in documents:

                        # Make sure document contains text
                        if (
                            document.page_content
                            and document.page_content.strip()
                        ):

                            # Change source to uploaded filename
                            document.metadata["source"] = (
                                uploaded_file.name
                            )

                            # Make sure source type exists
                            document.metadata["source_type"] = (
                                file_extension.replace(".", "").upper()
                            )

                            valid_documents.append(
                                document
                            )


                    # =================================================
                    # Add Valid Documents
                    # =================================================

                    if valid_documents:

                        all_documents.extend(
                            valid_documents
                        )

                        successfully_processed += 1

                        st.success(
                            f"Loaded {uploaded_file.name} "
                            f"successfully "
                            f"({len(valid_documents)} document section(s))."
                        )

                    else:

                        if file_extension == ".pdf":

                            st.warning(
                                f"No readable text was extracted "
                                f"from '{uploaded_file.name}'. "
                                f"The PDF may be scanned/image-based."
                            )

                        else:

                            st.warning(
                                f"No readable content found in "
                                f"'{uploaded_file.name}'."
                            )


                finally:

                    # =================================================
                    # Remove Temporary File
                    # =================================================

                    if os.path.exists(temp_path):

                        os.remove(temp_path)


                progress.progress(
                    (index + 1)
                    / len(uploaded_files)
                )


            status.empty()


            # ========================================================
            # Create Chunks and Vector Store
            # ========================================================

            if all_documents:

                with st.spinner(
                    "Splitting documents and creating embeddings..."
                ):

                    try:

                        chunks = split_documents(
                            all_documents
                        )


                        # =================================================
                        # Important: Check Chunks
                        # =================================================

                        if not chunks:

                            st.error(
                                "Documents were loaded, but no text "
                                "chunks were created. Please check "
                                "your chunking configuration."
                            )

                        else:

                            # Show useful information
                            st.info(
                                f"Created {len(chunks)} text chunks "
                                f"from {len(all_documents)} document section(s)."
                            )


                            # =================================================
                            # Create / Update Chroma Vector Database
                            # =================================================

                            create_vectorstore(
                                chunks
                            )


                            st.success(
                                f"Successfully processed "
                                f"{successfully_processed} "
                                f"document(s) and updated the "
                                f"vector database."
                            )


                    except Exception as e:

                        st.error(
                            f"Error while creating the vector database: {e}"
                        )

            else:

                st.error(
                    "No documents could be processed. "
                    "Please upload a readable PDF, DOCX, or TXT file."
                )


    st.divider()


    # ============================================================
    # Add Web Sources
    # ============================================================

    st.markdown(
        '<div class="sidebar-heading">'
        '🌐 Add Web Sources'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-text">'
        'Enter one URL per line.'
        '</div>',
        unsafe_allow_html=True
    )


    urls_text = st.text_area(
        "Website URLs",
        placeholder=(
            "https://example.com\n"
            "https://example.com/about\n"
            "https://example.com/article"
        ),
        height=120
    )


    # ============================================================
    # Process URLs
    # ============================================================

    if st.button(
        "🌐 Process URLs",
        use_container_width=True
    ):

        if not urls_text.strip():

            st.warning(
                "Please enter at least one URL."
            )

        else:

            urls = [
                url.strip()
                for url in urls_text.splitlines()
                if url.strip()
            ]


            all_url_documents = []

            progress = st.progress(0)

            status = st.empty()


            # =================================================
            # Process URLs
            # =================================================

            for index, url in enumerate(urls):

                status.write(
                    f"Processing: {url}"
                )

                try:

                    documents = load_url(
                        url
                    )

                    all_url_documents.extend(
                        documents
                    )

                except Exception as e:

                    st.warning(
                        f"Could not process {url}: {e}"
                    )


                progress.progress(
                    (index + 1)
                    / len(urls)
                )


            status.empty()


            # =================================================
            # Create Vector Store for URLs
            # =================================================

            if all_url_documents:

                with st.spinner(
                    "Splitting web content and creating embeddings..."
                ):

                    try:

                        chunks = split_documents(
                            all_url_documents
                        )


                        if not chunks:

                            st.error(
                                "Web content was loaded, but no "
                                "text chunks were created."
                            )

                        else:

                            st.info(
                                f"Created {len(chunks)} text chunks "
                                f"from {len(all_url_documents)} "
                                f"web source(s)."
                            )


                            create_vectorstore(
                                chunks
                            )


                            st.success(
                                f"Processed "
                                f"{len(all_url_documents)} "
                                f"web source(s) successfully."
                            )


                    except Exception as e:

                        st.error(
                            f"Error while creating the web "
                            f"vector database: {e}"
                        )

            else:

                st.error(
                    "No web sources could be processed."
                )


# ============================================================
# Main Page
# ============================================================

st.markdown(
    '<div class="main-title">'
    '🤖 Multi-Source RAG Chatbot'
    '</div>',
    unsafe_allow_html=True
)


st.markdown(
    '<div class="subtitle">'
    'Ask questions from your PDFs, DOCX, TXT files and web sources.'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# Display Previous Messages
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )


        # =====================================================
        # Display Sources
        # =====================================================

        if (
            message["role"] == "assistant"
            and message.get("sources")
        ):

            with st.expander(
                "📚 Sources"
            ):

                for source in message["sources"]:

                    st.write(
                        f"- {source}"
                    )


# ============================================================
# Chat Input
# ============================================================

question = st.chat_input(
    "Ask a question about your documents..."
)


# ============================================================
# Handle Question
# ============================================================

if question:

    # ========================================================
    # Save User Message
    # ========================================================

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )


    with st.chat_message(
        "user"
    ):

        st.markdown(
            question
        )


    # ========================================================
    # Chat History
    # ========================================================

    chat_history = [
        {
            "role": message["role"],
            "content": message["content"]
        }

        for message in st.session_state.messages[:-1]
    ]


    # ========================================================
    # Generate Answer
    # ========================================================

    with st.chat_message(
        "assistant"
    ):

        with st.spinner(
            "Searching your knowledge sources..."
        ):

            try:

                answer, sources = ask_question(
                    question=question,
                    chat_history=chat_history
                )


            except Exception as e:

                answer = (
                    "Sorry, I couldn't process "
                    "your question."
                )

                sources = []

                st.error(
                    str(e)
                )


        st.markdown(
            answer
        )


        # ====================================================
        # Display Sources
        # ====================================================

        if sources:

            with st.expander(
                "📚 Sources"
            ):

                for source in sources:

                    st.write(
                        f"- {source}"
                    )


    # ========================================================
    # Save Assistant Message
    # ========================================================

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources
        }
    )