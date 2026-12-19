
import os
import uuid
from datetime import datetime
from io import BytesIO
import streamlit as st
import pandas as pd
import numpy as np
import requests
from dotenv import load_dotenv
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker
from pypdf import PdfReader
from docx import Document
from openpyxl import Workbook
# Optional AI/search libraries
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_MODEL_AVAILABLE = True
except Exception:
    SENTENCE_MODEL_AVAILABLE = False
try:
    import pytesseract
    from PIL import Image
    OCR_AVAILABLE = True
except Exception:
    OCR_AVAILABLE = False
load_dotenv()
# ---------------- CONFIG ----------------
st.set_page_config(
    page_title="Student Notes Sharing Platform",
    page_icon="📚",
    layout="wide"
)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
# ---------------- DATABASE ----------------
Base = declarative_base()
engine = create_engine(
    "sqlite:///student_notes.db",
    connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(bind=engine)
class Note(Base):
    __tablename__ = "notes"
    id = Column(Integer, primary_key=True)
    title = Column(String(200), nullable=False)
    subject = Column(String(100), nullable=False)
    description = Column(Text)
    filename = Column(String(300), nullable=False)
    stored_filename = Column(String(300), nullable=False)
    filetype = Column(String(20))
    content = Column(Text)
    uploader = Column(String(100))
    upload_date = Column(DateTime, default=datetime.now)
Base.metadata.create_all(engine)
# ---------------- TEXT EXTRACTION ----------------
def extract_text(file_bytes, filetype):
    try:
        if filetype == "pdf":
            reader = PdfReader(BytesIO(file_bytes))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        if filetype == "docx":
            doc = Document(BytesIO(file_bytes))
            return "\n".join(p.text for p in doc.paragraphs)
    except Exception as e:
        return "Text extraction failed: " + str(e)
    return ""
# ---------------- KEYWORD SEARCH ----------------
def keyword_search(notes, query):
    if not notes:
        return []
    documents = [
        (n.title + " " + n.subject + " " + (n.description or "") + " " + (n.content or ""))
        for n in notes
    ]
    if SKLEARN_AVAILABLE:
        try:
            vectorizer = TfidfVectorizer(stop_words="english")
            matrix = vectorizer.fit_transform(documents + [query])
            scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
            return [notes[i] for i in np.argsort(scores)[::-1] if scores[i] > 0]
        except Exception:
            pass
    query_words = query.lower().split()
    return [
        n for n, text in zip(notes, documents)
        if any(word in text.lower() for word in query_words)
    ]
# ---------------- SEMANTIC SEARCH ----------------
@st.cache_resource
def load_sentence_model():
    return SentenceTransformer("all-MiniLM-L6-v2")
def semantic_search(notes, query):
    if not SENTENCE_MODEL_AVAILABLE:
        return keyword_search(notes, query)
    try:
        model = load_sentence_model()
        documents = [
            n.title + " " + n.subject + " " + (n.description or "") + " " + (n.content or "")
            for n in notes
        ]
        doc_embeddings = model.encode(documents)
        query_embedding = model.encode([query])
        scores = cosine_similarity(query_embedding, doc_embeddings)[0]
        ranked = sorted(zip(notes, scores), key=lambda x: x[1], reverse=True)
        return [n for n, score in ranked if score > 0.20]
    except Exception:
        return keyword_search(notes, query)
# ---------------- HEADER ----------------
st.title("📚 Student Notes Sharing Platform")
st.write("Upload, Search, Share and Download Study Notes")
st.markdown("---")
# ---------------- NAVIGATION ----------------
page = st.sidebar.radio(
    "Navigation",
    ["Home", "Upload Notes", "Search Notes", "All Notes", "About"]
)
# ---------------- HOME ----------------
if page == "Home":
    db = SessionLocal()
    total = db.query(Note).count()
    subjects = db.query(Note.subject).distinct().count()
    db.close()
    c1, c2 = st.columns(2)
    c1.metric("Total Notes", total)
    c2.metric("Total Subjects", subjects)
    st.subheader("Welcome Students!")
    st.write("Share your academic notes and access study materials uploaded by others.")
    st.info("Use the sidebar to upload, search, or download notes.")
# ---------------- UPLOAD ----------------
elif page == "Upload Notes":
    st.header("📤 Upload Study Notes")
    with st.form("upload_form"):
        title = st.text_input("Note Title")
        subject = st.selectbox(
            "Subject",
            ["DAA", "Machine Learning", "Python", "Java",
             "Computer Networks", "AI", "DBMS", "Other"]
        )
        description = st.text_area("Description")
        uploader = st.text_input("Student Name")
        uploaded_file = st.file_uploader(
            "Choose PDF or DOCX",
            type=["pdf", "docx"]
        )
        submit = st.form_submit_button("Upload Notes")
    if submit:
        if not title or uploaded_file is None:
            st.error("Enter a title and select a file.")
        else:
            file_bytes = uploaded_file.getvalue()
            filetype = uploaded_file.name.rsplit(".", 1)[-1].lower()
            stored_filename = str(uuid.uuid4()) + "." + filetype
            file_path = os.path.join(UPLOAD_FOLDER, stored_filename)
            with open(file_path, "wb") as f:
                f.write(file_bytes)
            content = extract_text(file_bytes, filetype)
            db = SessionLocal()
            note = Note(
                title=title,
                subject=subject,
                description=description,
                filename=uploaded_file.name,
                stored_filename=stored_filename,
                filetype=filetype,
                content=content,
                uploader=uploader or "Anonymous",
                upload_date=datetime.now()
            )
            db.add(note)
            db.commit()
            db.close()
            st.success("Notes uploaded successfully!")
# ---------------- SEARCH ----------------
elif page == "Search Notes":
    st.header("🔍 Search Notes")
    query = st.text_input("Enter title, subject or keywords")
    method = st.radio(
        "Search Type",
        ["Keyword Search", "AI Semantic Search"],
        horizontal=True
    )
    if st.button("Search Notes"):
        db = SessionLocal()
        notes = db.query(Note).all()
        db.close()
        if not query.strip():
            st.warning("Enter a search query.")
        elif not notes:
            st.warning("No notes uploaded yet.")
        else:
            with st.spinner("Searching notes..."):
                if method == "AI Semantic Search":
                    results = semantic_search(notes, query)
                else:
                    results = keyword_search(notes, query)
            if results:
                st.success("Found " + str(len(results)) + " notes")
                for note in results:
                    with st.container(border=True):
                        st.subheader(note.title)
                        st.write("Subject:", note.subject)
                        st.write("Description:", note.description or "No description")
                        st.write("Uploader:", note.uploader)
                        if note.content:
                            with st.expander("Preview Text"):
                                st.text(note.content[:4000])
                        path = os.path.join(UPLOAD_FOLDER, note.stored_filename)
                        if os.path.exists(path):
                            with open(path, "rb") as f:
                                st.download_button(
                                    "Download Notes",
                                    f.read(),
                                    file_name=note.filename,
                                    key="search_download_" + str(note.id)
                                )
            else:
                st.warning("No matching notes found.")
# ---------------- ALL NOTES ----------------
elif page == "All Notes":
    st.header("📖 All Available Notes")
    db = SessionLocal()
    notes = db.query(Note).order_by(Note.upload_date.desc()).all()
    db.close()
    if notes:
        df = pd.DataFrame([
            {
                "Title": n.title,
                "Subject": n.subject,
                "Uploader": n.uploader,
                "Date": n.upload_date.strftime("%d-%m-%Y")
            }
            for n in notes
        ])
        st.dataframe(df, use_container_width=True, hide_index=True)
        subjects = ["All"] + sorted(set(n.subject for n in notes))
        selected = st.selectbox("Filter Subject", subjects)
        for note in notes:
            if selected == "All" or note.subject == selected:
                with st.container(border=True):
                    st.subheader(note.title)
                    st.write("Subject:", note.subject)
                    st.write("Description:", note.description or "No description")
                    path = os.path.join(UPLOAD_FOLDER, note.stored_filename)
                    if os.path.exists(path):
                        with open(path, "rb") as f:
                            st.download_button(
                                "Download",
                                f.read(),
                                file_name=note.filename,
                                key="all_download_" + str(note.id)
                            )
    else:
        st.info("No notes available. Upload your first note.")
# ---------------- ABOUT ----------------
elif page == "About":
    st.header("About This Project")
    st.write(
        "Student Notes Sharing Platform is a Python web application "
        "that allows students to upload, search, and download study materials."
    )
    st.subheader("Technologies Used")
    st.write("""
    - Python 3.11.9
    - Streamlit
    - SQLAlchemy
    - Pandas and NumPy
    - Scikit-learn
    - Sentence Transformers
    - PyPDF
    - Python-docx
    - Pytesseract
    """)

