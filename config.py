import os

# Pinecone configuration
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "your-pinecone-api-key-here")  # Set your Pinecone API key as environment variable
PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT", "us-west1-gcp")  # Default environment
INDEX_NAME = "docufusion-index"

# Embedding model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384  # Dimension for all-MiniLM-L6-v2

# Upload directory
UPLOAD_DIR = "uploads"

# Chunking parameters
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Query parameters
TOP_K = 3
