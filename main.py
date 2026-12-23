import os
import tempfile
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

load_dotenv()


def get_groq_api_key():
    """Read the API key from environment variables or the local .env file."""
    api_key = os.getenv("GROQ_API_KEY")

    # Streamlit Community Cloud stores deployed secrets in st.secrets,
    # not automatically in the process environment.
    if not api_key:
        try:
            import streamlit as st
            api_key = st.secrets.get("GROQ_API_KEY")
        except Exception:
            api_key = None

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Add it to your local .env file "
            "or to your Streamlit app Secrets."
        )
    return api_key


@lru_cache(maxsize=1)
def get_llm():
    """Create the Groq client only when a question is asked."""
    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        api_key=get_groq_api_key(),
    )


@lru_cache(maxsize=1)
def get_embeddings():
    """Load the embedding model once per running app process."""
    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5"
    )


def process_resumes(files):
    """
    Process Streamlit UploadedFile objects (or file paths) into a FAISS store.
    Returns (vectorstore, status_message).
    """
    if not files:
        return None, "Please upload at least one resume PDF."

    all_documents = []
    processed_count = 0

    try:
        for uploaded_file in files:
            original_name = getattr(uploaded_file, "name", None)

            # Streamlit UploadedFile objects provide getvalue().
            if hasattr(uploaded_file, "getvalue"):
                file_bytes = uploaded_file.getvalue()
                display_name = Path(original_name or "resume.pdf").name
            else:
                file_path = str(uploaded_file)
                display_name = Path(file_path).name
                with open(file_path, "rb") as source_file:
                    file_bytes = source_file.read()

            if not file_bytes:
                continue

            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    suffix=".pdf", delete=False
                ) as temp_file:
                    temp_file.write(file_bytes)
                    temp_path = temp_file.name

                loader = PyPDFLoader(temp_path)
                documents = loader.load()

                for doc in documents:
                    if doc.page_content.strip():
                        # Preserve the user's original filename in citations.
                        doc.metadata["source"] = display_name
                        all_documents.append(doc)
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

            processed_count += 1

        if not all_documents:
            return None, "No readable text was found in the uploaded PDFs."

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )
        chunks = splitter.split_documents(all_documents)

        if not chunks:
            return None, "No text chunks could be generated from these PDFs."

        vectorstore = FAISS.from_documents(
            chunks,
            get_embeddings(),
        )

        status = (
            "### Processing completed!\n\n"
            f"- **Resumes processed:** {processed_count}\n"
            f"- **PDF pages extracted:** {len(all_documents)}\n"
            f"- **Text chunks created:** {len(chunks)}\n"
            "- **Vector database:** FAISS"
        )
        return vectorstore, status

    except Exception as exc:
        return None, f"Resume processing failed: {type(exc).__name__}: {exc}"


def ask_question(question, vectorstore):
    """Retrieve relevant resume chunks and ask the Groq model."""
    if vectorstore is None:
        return "Please upload and process resumes first."

    if not question or not question.strip():
        return "Please enter a recruiter question."

    try:
        relevant_docs = vectorstore.similarity_search_with_score(
            question.strip(),
            k=5,
        )

        if not relevant_docs:
            return "No relevant resume information was found."

        context_parts = []
        for doc, score in relevant_docs:
            source = Path(
                str(doc.metadata.get("source", "Unknown"))
            ).name
            page = doc.metadata.get("page", "Unknown")

            # PyPDFLoader page metadata is zero-based; display page numbers
            # starting from 1 when the value is numeric.
            display_page = page + 1 if isinstance(page, int) else page

            context_parts.append(
                f"Resume Source: {source}\n"
                f"Page: {display_page}\n"
                f"Content: {doc.page_content}\n"
                f"FAISS Distance: {score}\n"
                "--------------------------------"
            )

        context = "\n\n".join(context_parts)

        prompt = f"""
            You are an AI Resume Parser and Recruitment Assistant.

            Answer the recruiter using ONLY the resume information provided.

            INSTRUCTIONS:
            1. Never invent candidate details or qualifications.
            2. Clearly mention information that is unavailable.
            3. Mention the source resume and page number for important claims.
            4. Compare candidates using job-related criteria only.
            5. Never make hiring decisions based on protected characteristics.
            6. Present answers in a clear, structured format.
            7. Never assume missing skills.
            8. Distinguish explicitly mentioned skills from inferred skills.
            9. Provide resume evidence for important claims.
            10. Mention when retrieved information is insufficient.
            11. Never treat similarity scores as candidate quality.

            RESUME CONTEXT:
            {context}

            RECRUITER QUESTION:
            {question}

            Provide a clear and structured answer.
            """

        response = get_llm().invoke(prompt)
        return response.content

    except Exception as exc:
        return f"Error generating answer: {type(exc).__name__}: {exc}"