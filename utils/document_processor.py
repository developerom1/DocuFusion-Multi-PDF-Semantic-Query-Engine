import os
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from config import CHUNK_SIZE, CHUNK_OVERLAP, UPLOAD_DIR

def load_pdfs(files):
    """
    Load multiple PDF files and extract text.
    :param files: List of uploaded file objects (FastAPI UploadFile)
    :return: Dict with filename as key and extracted text as value
    """
    documents = {}
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    for file in files:
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as f:
            f.write(file.file.read())
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text()
        documents[file.filename] = text
    return documents

def split_into_chunks(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Split text into chunks using LangChain's RecursiveCharacterTextSplitter.
    :param text: Full text string
    :param chunk_size: Size of each chunk
    :param overlap: Overlap between chunks
    :return: List of text chunks
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    return splitter.split_text(text)
