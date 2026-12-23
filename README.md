# TalentIQ – AI Resume Intelligence

An AI-powered resume analysis and recruitment assistant
built using Python, LangChain, Groq, Hugging Face,
FAISS and Gradio.

## Features

- Upload multiple PDF resumes.
- Extract resume information using PyPDFLoader.
- Split documents into text chunks.
- Generate embeddings using Hugging Face.
- Store embeddings using FAISS.
- Retrieve relevant resume information.
- Answer recruiter questions using Groq LLM.
- Provide source resume and page references.
- Custom Gradio interface with CSS.

## Technology Stack

- Python
- Gradio
- LangChain
- Groq
- Hugging Face Embeddings
- FAISS
- PyPDF

## Project Architecture

PDF Upload → Text Extraction → Text Chunking
→ Embeddings → FAISS Vector Database
→ Similarity Search → Groq LLM → AI Response

## Run Locally

1. Clone the repository.
2. Install dependencies:

   pip install -r requirements.txt

3. Create a .env file and add your Groq API key:

   GROQ_API_KEY=your_api_key

4. Run:

   python main.py

## Author

SAMIR SHAIKH

## Disclaimer

AI-generated resume analysis may be incomplete.
Recruiters should verify information against
the original resume.