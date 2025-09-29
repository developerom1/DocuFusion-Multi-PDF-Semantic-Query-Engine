# DocuFusion – Multi-PDF Semantic Query Engine

A FastAPI-based semantic query engine for multiple PDF documents using Pinecone vector database.

## Features

- **API1**: Upload multiple PDFs, process text, chunk, embed, and store in Pinecone
- **API2**: List all uploaded documents
- **API3**: Semantic search across documents with query responses

## Setup

1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Set environment variables:
   - `PINECONE_API_KEY`: Your Pinecone API key
   - `PINECONE_ENVIRONMENT`: Pinecone environment (default: us-west1-gcp)
4. Run the server: `uvicorn main:app --reload`

## API Endpoints

- `POST /api/v1/upload`: Upload PDFs
- `GET /api/v1/documents`: List documents
- `POST /api/v1/query`: Query documents

## Technologies

- FastAPI
- LangChain
- Sentence Transformers
- Pinecone
- PyPDF2
