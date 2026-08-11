from openai import OpenAI

from src.config import (
    OPENAI_API_KEY,
    LLM_MODEL
)

from src.retriever import get_retriever


# ============================================================
# OpenAI Client
# ============================================================

client = OpenAI(
    api_key=OPENAI_API_KEY
)


# ============================================================
# System Prompt
# ============================================================

SYSTEM_PROMPT = """
You are a professional Retrieval-Augmented Generation (RAG)
assistant.

Your job is to answer questions using the retrieved context
from the user's knowledge sources.

Rules:

1. Use the retrieved context as the primary source.

2. Do not invent facts.

3. If the retrieved context does not contain enough information
   to answer the question, say:

   "I couldn't find this information in the provided sources."

4. Use conversation history to understand references such as:
   "it", "they", "he", "she", "that", "this", etc.

5. Give clear and concise answers.

6. When useful, mention the source from which the information
   was retrieved.

7. Do not pretend that information exists in the sources when
   it does not.

8. If multiple sources provide relevant information, combine
   them carefully.
"""


# ============================================================
# Format Documents
# ============================================================

def format_context(
    documents
):

    context_parts = []

    for index, document in enumerate(
        documents
    ):

        source = document.metadata.get(
            "source",
            "Unknown"
        )

        source_type = document.metadata.get(
            "source_type",
            "Unknown"
        )

        page = document.metadata.get(
            "page",
            None
        )

        if page is not None:

            source_info = (
                f"{source} | "
                f"Page {page + 1}"
            )

        else:

            source_info = source

        context_parts.append(
            f"""
SOURCE {index + 1}

Type:
{source_type}

Source:
{source_info}

Content:
{document.page_content}
"""
        )

    return "\n".join(
        context_parts
    )


# ============================================================
# Format Chat History
# ============================================================

def format_chat_history(
    chat_history
):

    if not chat_history:

        return "No previous conversation."

    history_parts = []

    for message in chat_history:

        role = message.get(
            "role",
            "unknown"
        )

        content = message.get(
            "content",
            ""
        )

        history_parts.append(
            f"{role.capitalize()}: {content}"
        )

    return "\n".join(
        history_parts
    )


# ============================================================
# Ask Question
# ============================================================

def ask_question(
    question,
    chat_history=None
):

    if chat_history is None:

        chat_history = []

    # --------------------------------------------------------
    # Get fresh retriever
    # --------------------------------------------------------

    retriever = get_retriever(
        k=5
    )

    # --------------------------------------------------------
    # Retrieve relevant documents
    # --------------------------------------------------------

    documents = retriever.invoke(
        question
    )

    # --------------------------------------------------------
    # Format context
    # --------------------------------------------------------

    context = format_context(
        documents
    )

    # --------------------------------------------------------
    # Format history
    # --------------------------------------------------------

    history = format_chat_history(
        chat_history
    )

    # --------------------------------------------------------
    # Build prompt
    # --------------------------------------------------------

    user_prompt = f"""
Conversation History:

{history}


Retrieved Context:

{context}


Current Question:

{question}


Answer the current question using the
retrieved context.

If the answer is not available in the
retrieved context, clearly say that you
could not find the information in the
provided sources.
"""

    # --------------------------------------------------------
    # OpenAI API
    # --------------------------------------------------------

    response = client.chat.completions.create(
        model=LLM_MODEL,

        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],

        temperature=0.2
    )

    # --------------------------------------------------------
    # Answer
    # --------------------------------------------------------

    answer = response.choices[
        0
    ].message.content

    # --------------------------------------------------------
    # Sources
    # --------------------------------------------------------

    sources = []

    for document in documents:

        source = document.metadata.get(
            "source",
            "Unknown"
        )

        if source not in sources:

            sources.append(
                source
            )

    return answer, sources