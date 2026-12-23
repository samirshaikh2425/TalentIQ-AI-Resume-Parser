import os
import gradio as gr

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq


# =====================================================
# 1. LOAD ENVIRONMENT VARIABLES
# =====================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY not found! Please check your .env file."
    )


# =====================================================
# 2. INITIALIZE GROQ LLM
# =====================================================

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    api_key=GROQ_API_KEY
)


# =====================================================
# 3. INITIALIZE HUGGING FACE EMBEDDINGS
# =====================================================

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5"
)


# =====================================================
# 4. PROCESS RESUMES
# =====================================================

def process_resumes(files):

    if not files:
        return None, "⚠️ Please upload at least one resume."

    all_documents = []

    try:

        for file_path in files:

            loader = PyPDFLoader(file_path)
            documents = loader.load()

            for doc in documents:
                if doc.page_content.strip():
                    all_documents.append(doc)

        if not all_documents:
            return None, "⚠️ No readable content found in PDFs."

        # TEXT CHUNKING

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(all_documents)

        if not chunks:
            return None, "⚠️ No text chunks were generated."

        # CREATE FAISS VECTOR DATABASE

        vectorstore = FAISS.from_documents(
            chunks,
            embeddings
        )

        return (
            vectorstore,
            f"""
            ### ✅ Processing Completed!

            - **Resumes processed:** {len(files)}
            - **PDF pages extracted:** {len(all_documents)}
            - **Text chunks created:** {len(chunks)}
            - **Vector database:** FAISS
            """
        )

    except Exception as e:

        return None, f"❌ Processing failed: {str(e)}"


# =====================================================
# 5. RAG QUESTION ANSWERING
# =====================================================

def ask_question(question, vectorstore):

    if vectorstore is None:
        return "⚠️ Please upload and process resumes first."

    if not question or not question.strip():
        return "⚠️ Please enter a recruiter question."

    try:

        # RETRIEVE RELEVANT DOCUMENTS

        relevant_docs = vectorstore.similarity_search_with_score(
            question,
            k=5
        )

        if not relevant_docs:
            return "No relevant resume information found."

        # BUILD CONTEXT

        context = ""

        for doc, score in relevant_docs:

            source = os.path.basename(
                doc.metadata.get("source", "Unknown")
            )

            page = doc.metadata.get("page", "Unknown")

            context += (
                f"\nResume Source: {source}\n"
                f"Page: {page}\n"
                f"Content: {doc.page_content}\n"
                f"FAISS Distance: {score}\n"
                "--------------------------------\n"
            )

        # PROMPT

        prompt = f"""
        You are an AI Resume Parser and Recruitment Assistant.

        Your task is to help recruiters analyze candidate resumes.

        INSTRUCTIONS:

        1. Answer using ONLY the resume information provided.
        2. Never invent candidate details or qualifications.
        3. Clearly mention unavailable information.
        4. Mention the source resume and page number.
        5. Compare candidates using job-related criteria only.
        6. Never make hiring decisions based on protected characteristics.
        7. Present answers in a structured format.
        8. Never assume missing skills.
        9. Distinguish explicitly mentioned skills from inferred skills.
        10. Provide resume evidence for every important claim.
        11. Mention when retrieved information is insufficient.
        12. Never treat similarity scores as candidate quality.

        RESUME CONTEXT:

        {context}

        RECRUITER QUESTION:

        {question}

        Provide a clear and structured answer.
        """

        # GENERATE RESPONSE

        response = llm.invoke(prompt)

        return response.content

    except Exception as e:

        return f"❌ Error generating answer: {str(e)}"


# =====================================================
# 6. GRADIO INTERFACE
# =====================================================

with gr.Blocks(
    title="TalentIQ | AI Resume Intelligence",
    css_paths=["static/style.css"],
    theme=gr.themes.Soft()
) as demo:

    gr.Markdown(
        """
        # TalentIQ
        <div class="subtitle">
            AI-Powered Resume Intelligence & Recruitment Assistant
        </div>
        """,
        elem_classes=["main-title"]
    )

    gr.Markdown(
        """
        ### Step 1: Upload Resumes
        Upload one or multiple PDF resumes.
        """
    )

    files = gr.File(
        label="Upload Resume PDFs",
        file_count="multiple",
        file_types=[".pdf"],
        type="filepath"
    )

    process_btn = gr.Button(
        "⚡ Process Resumes",
        variant="primary"
    )

    status = gr.Markdown(
        value="Upload your resumes to get started."
    )

    vectorstore_state = gr.State(value=None)

    process_btn.click(
        fn=process_resumes,
        inputs=files,
        outputs=[vectorstore_state, status]
    )

    gr.Markdown("---")

    gr.Markdown(
        """
        ### Step 2: Ask Recruiter Questions

        Ask questions about candidate skills, experience,
        education and qualifications.
        """
    )

    question = gr.Textbox(
        label="Ask Recruiter Question",
        placeholder="Find candidates with Python and SQL skills",
        lines=2
    )

    ask_btn = gr.Button(
        "Ask AI",
        variant="primary"
    )

    answer = gr.Markdown(
        label="AI Response"
    )

    ask_btn.click(
        fn=ask_question,
        inputs=[question, vectorstore_state],
        outputs=answer
    )

    gr.Markdown(
        """
        ---
        **Powered by:** LangChain | Groq | Hugging Face |
        FAISS | Gradio
        """
    )


# =====================================================
# 7. LAUNCH APPLICATION
# =====================================================

if __name__ == "__main__":

    demo.launch(
        share=False
    )