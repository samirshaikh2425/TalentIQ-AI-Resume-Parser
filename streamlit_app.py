import streamlit as st

from main import ask_question, process_resumes

# ==============================
# PAGE CONFIGURATION
# ==============================

st.set_page_config(
    page_title="TalentIQ | AI Resume Intelligence",
    page_icon="📄",
    layout="wide",
)

# ==============================
# LOAD CUSTOM CSS
# ==============================

try:
    with open("static/style.css", "r", encoding="utf-8") as css_file:
        st.markdown(
            f"<style>{css_file.read()}</style>",
            unsafe_allow_html=True,
        )
except FileNotFoundError:
    pass

# ==============================
# SESSION STATE INITIALIZATION
# ==============================

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "processing_status" not in st.session_state:
    st.session_state.processing_status = (
        "Upload your resumes to get started."
    )

if "last_answer" not in st.session_state:
    st.session_state.last_answer = ""

if "upload_key" not in st.session_state:
    st.session_state.upload_key = 0

# ==============================
# HEADER
# ==============================

st.markdown(
    """
    <div class="hero">
        <h1>✦ TalentIQ</h1>
        <p>Intelligent Resume Analysis • AI-Powered Recruitment</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================
# STEP 1: UPLOAD RESUMES
# ==============================

with st.container(border=True):

    st.markdown("## Step 1: 📄 Upload Resumes")

    st.write(
        "Upload one or multiple PDF resumes to begin "
        "intelligent analysis."
    )

    uploaded_files = st.file_uploader(
        "Choose your resume PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"resume_uploader_{st.session_state.upload_key}",
    )

    # Two buttons side by side
    col1, col2 = st.columns(2)

    with col1:
        process_clicked = st.button(
            "⚡ Process Resumes",
            use_container_width=True,
            key="process_resumes_button",
        )

    with col2:
        clear_clicked = st.button(
            "🗑️ Clear All",
            use_container_width=True,
            key="clear_all_button",
        )

    # ==============================
    # PROCESS RESUMES
    # ==============================

    if process_clicked:

        if not uploaded_files:

            st.warning("Please upload at least one PDF resume.")

        else:

            # Clear previous results before processing
            st.session_state.vectorstore = None
            st.session_state.last_answer = ""

            with st.spinner(
                "Reading resumes, creating text chunks "
                "and building FAISS index..."
            ):

                try:
                    vectorstore, status = process_resumes(
                        uploaded_files
                    )

                    st.session_state.vectorstore = vectorstore
                    st.session_state.processing_status = status

                    if vectorstore is not None:
                        st.success(
                            "Resume processing completed successfully!"
                        )
                    else:
                        st.error(
                            "Resume processing could not be completed."
                        )

                except Exception as e:

                    st.session_state.vectorstore = None

                    st.session_state.processing_status = (
                        f"Processing failed: {str(e)}"
                    )

                    st.error(st.session_state.processing_status)

    # ==============================
    # CLEAR ALL RESUMES
    # ==============================

    if clear_clicked:

        # Reset uploader by changing its key
        st.session_state.upload_key += 1

        # Clear processed resume data
        st.session_state.vectorstore = None

        # Reset status
        st.session_state.processing_status = (
            "Upload your resumes to get started."
        )

        # Clear previous AI response
        st.session_state.last_answer = ""

        # Refresh the application
        st.rerun()


# Display processing status
st.info(st.session_state.processing_status)

# ==============================
# STEP 2: ASK RECRUITER QUESTIONS
# ==============================

st.divider()

st.markdown("## Step 2: 💬 Ask Recruiter Questions")

st.write(
    "Ask about skills, experience, education or qualifications "
    "contained in the uploaded resumes."
)

with st.form("question_form"):

    question = st.text_area(
        "Ask Recruiter Question",
        placeholder="Find candidates with Python and SQL skills",
        height=100,
    )

    ask_clicked = st.form_submit_button(
        "🤖 Ask AI",
        type="primary",
        use_container_width=True,
    )

# ==============================
# AI QUESTION PROCESSING
# ==============================

if ask_clicked:

    if not question.strip():

        st.warning("Please enter a recruiter question.")

    elif st.session_state.vectorstore is None:

        st.warning("Please upload and process resumes first.")

    else:

        with st.spinner(
            "Searching resumes and generating an answer..."
        ):

            try:
                st.session_state.last_answer = ask_question(
                    question,
                    st.session_state.vectorstore,
                )

            except Exception as e:

                st.error(f"Unable to generate an answer: {str(e)}")

# ==============================
# DISPLAY AI RESPONSE
# ==============================

if st.session_state.last_answer:

    st.markdown("### ✨ AI Response")

    with st.container(border=True):
        st.markdown(st.session_state.last_answer)

# ==============================
# FOOTER
# ==============================

st.divider()

st.markdown(
    """
    <div class="footer">
        Powered by LangChain · Groq · Hugging Face · FAISS · Streamlit
        <br><br>
        © 2026 TalentIQ | AI Resume Intelligence
    </div>
    """,
    unsafe_allow_html=True,
)