# TalentIQ – AI Resume Intelligence

TalentIQ is an AI-powered resume analysis application that helps recruiters analyze multiple PDF resumes and retrieve relevant candidate information using Retrieval-Augmented Generation (RAG).

## Features

- Upload multiple PDF resumes.
- Extract text from resumes.
- Split documents into smaller text chunks.
- Generate embeddings using Hugging Face.
- Store and search resume information using FAISS.
- Ask natural-language questions about resumes.
- Generate context-aware answers using Groq LLM.
- Display resume source filenames and page references.

## Tech Stack

- **Language:** Python
- **Frontend:** Streamlit
- **RAG Framework:** LangChain
- **Embedding Model:** BAAI/bge-base-en-v1.5
- **Vector Database:** FAISS
- **LLM:** Groq (openai/gpt-oss-120b)
- **PDF Processing:** PyPDF

## Project Structure

```text
TalentIQ/
├── main.py
├── streamlit_app.py
├── requirements.txt
├── README.md
├── .gitignore
└── static/
    └── style.css
```

## Local Setup

**1. Clone the repository**

```bash
git clone https://github.com/samirshaikh2425/TalentIQ-AI-Resume-Parser.git
cd TalentIQ-AI-Resume-Parser
```

**2. Create a virtual environment**

```bash
python -m venv venv
venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Configure API key**

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
```

**5. Run the application**

```
streamlit run streamlit_app.py

or

python -m streamlit run streamlit_app.py
```



## Author

**SAMIR SHAIKH**

GitHub: [samirshaikh2425](https://github.com/samirshaikh2425)