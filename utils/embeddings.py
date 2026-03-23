import numpy as np
import pickle
from typing import List, Tuple
from openai import OpenAI


def get_embedding(text: str, api_key: str, model: str = "text-embedding-3-small") -> List[float]:
    """
    Generate an embedding vector for a single text string using OpenAI.
    """
    client = OpenAI(api_key=api_key)
    response = client.embeddings.create(
        input=text,
        model=model
    )
    return response.data[0].embedding


def build_vector_store(chunks: List[str], api_key: str) -> dict:
    """
    Build a simple in-memory FAISS-style vector store from text chunks.
    Embeds all chunks and stores them with their index.

    Returns a dict with:
        - embeddings: numpy array of shape (n_chunks, embedding_dim)
        - chunks: original text chunks
    """
    print(f"Embedding {len(chunks)} chunks...")
    embeddings = []

    for i, chunk in enumerate(chunks):
        embedding = get_embedding(chunk, api_key=api_key)
        embeddings.append(embedding)

    embeddings_array = np.array(embeddings, dtype=np.float32)

    # L2 normalise for cosine similarity via dot product
    norms = np.linalg.norm(embeddings_array, axis=1, keepdims=True)
    embeddings_array = embeddings_array / (norms + 1e-10)

    return {
        "embeddings": embeddings_array,
        "chunks": chunks
    }


def retrieve_relevant_chunks(
    query: str,
    vector_store: dict,
    top_k: int = 3,
    api_key: str = None
) -> List[str]:
    """
    Retrieve the top-k most relevant chunks for a query using cosine similarity.

    Args:
        query: User's question
        vector_store: Dict with embeddings array and chunks list
        top_k: Number of chunks to return
        api_key: OpenAI API key for query embedding

    Returns:
        List of top-k relevant text chunks
    """
    query_embedding = get_embedding(query, api_key=api_key)
    query_vec = np.array(query_embedding, dtype=np.float32)

    # Normalise query vector
    query_vec = query_vec / (np.linalg.norm(query_vec) + 1e-10)

    # Cosine similarity via dot product (both vectors normalised)
    similarities = np.dot(vector_store["embeddings"], query_vec)

    # Get top-k indices sorted by descending similarity
    top_indices = np.argsort(similarities)[::-1][:top_k]

    return [vector_store["chunks"][i] for i in top_indices]
