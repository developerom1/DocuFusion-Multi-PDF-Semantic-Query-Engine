from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
import uuid
from utils.document_processor import load_pdfs, split_into_chunks
from utils.vector_store import store_embeddings, list_documents, semantic_search

app = FastAPI(title="DocuFusion Multi-PDF Semantic Query Engine", version="1.0.0")

class QueryRequest(BaseModel):
    query: str
    doc_ids: Optional[List[str]] = None

@app.post("/api/v1/upload")
async def upload_pdfs(files: List[UploadFile] = File(...)):
    """
    API1: Upload multiple PDFs, process, chunk, embed, and store in Pinecone.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")
    try:
        documents = load_pdfs(files)
        doc_ids = []
        for filename, text in documents.items():
            doc_id = str(uuid.uuid4())
            chunks = split_into_chunks(text)
            store_embeddings(chunks, doc_id, filename)
            doc_ids.append({"id": doc_id, "filename": filename})
        return JSONResponse(content={"message": "PDFs processed and stored successfully", "documents": doc_ids})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing PDFs: {str(e)}")

@app.get("/api/v1/documents")
async def get_documents():
    """
    API2: Retrieve list of all documents.
    """
    try:
        docs = list_documents()
        return JSONResponse(content={"documents": docs})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving documents: {str(e)}")

@app.post("/api/v1/query")
async def query_documents(request: QueryRequest):
    """
    API3: Perform semantic query on documents.
    """
    try:
        # Fetch documents if doc_ids provided, but for simplicity, search all
        results = semantic_search(request.query)
        return JSONResponse(content={"results": results})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error querying documents: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
