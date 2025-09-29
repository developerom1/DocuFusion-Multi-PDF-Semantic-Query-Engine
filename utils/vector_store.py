import pinecone
from sentence_transformers import SentenceTransformer
from config import PINECONE_API_KEY, PINECONE_ENVIRONMENT, INDEX_NAME, EMBEDDING_MODEL, EMBEDDING_DIMENSION, TOP_K

def init_pinecone():
    """
    Initialize Pinecone connection and create index if it doesn't exist.
    """
    pinecone.init(api_key=PINECONE_API_KEY, environment=PINECONE_ENVIRONMENT)
    if INDEX_NAME not in pinecone.list_indexes():
        pinecone.create_index(name=INDEX_NAME, dimension=EMBEDDING_DIMENSION, metric="cosine")
    return pinecone.Index(INDEX_NAME)

def store_embeddings(chunks, doc_id, filename):
    """
    Generate embeddings for chunks and store in Pinecone.
    :param chunks: List of text chunks
    :param doc_id: Unique document ID
    :param filename: Original filename
    """
    index = init_pinecone()
    model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = model.encode(chunks)
    vectors = []
    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        vector_id = f"{doc_id}_chunk_{i}"
        vectors.append({
            "id": vector_id,
            "values": embedding.tolist(),
            "metadata": {"text": chunk, "doc_id": doc_id, "filename": filename, "chunk_id": i}
        })
    index.upsert(vectors=vectors)

def list_documents():
    """
    List all unique documents stored in Pinecone.
    :return: List of dicts with doc_id and filename
    """
    index = init_pinecone()
    # Query with a dummy vector to get all metadata (Pinecone doesn't support direct listing)
    # For simplicity, assume we have a way; in practice, maintain a separate list or use describe_index_stats
    stats = index.describe_index_stats()
    # This is approximate; for exact list, we'd need to store doc_ids separately
    # For now, return empty list; in real implementation, use a DB or cache
    return []  # Placeholder; implement properly if needed

def semantic_search(query, top_k=TOP_K):
    """
    Perform semantic search on the query.
    :param query: Query string
    :param top_k: Number of top results
    :return: List of dicts with chunk text and score
    """
    index = init_pinecone()
    model = SentenceTransformer(EMBEDDING_MODEL)
    query_embedding = model.encode([query])[0]
    results = index.query(vector=query_embedding.tolist(), top_k=top_k, include_metadata=True)
    return [{"chunk": match["metadata"]["text"], "score": match["score"], "doc_id": match["metadata"]["doc_id"]} for match in results["matches"]]
