# rag/rag_pipeline.py
#
# WHAT THIS FILE DOES:
# 1. Reads the company document
# 2. Splits it into small chunks
# 3. Turns each chunk into a vector (embedding)
# 4. Stores everything in ChromaDB
# 5. Provides a function to search: given a user question,
#    find the most relevant chunks from the company docs
#
# WHO DOES WHAT:
# - Developer: wrote this pipeline and set it up
# - User: asks questions (handled later in chatbot)
# - Assistant: uses the retrieved chunks to answer (handled later)

import os
import chromadb
from sentence_transformers import SentenceTransformer

# ── Constants ────────────────────────────────────────────────────────
# The embedding model — converts text to vectors
# "all-MiniLM-L6-v2" is small, fast, and good enough for our use case
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ChromaDB collection name — think of it as a "table" in a database
COLLECTION_NAME = "muller_knowledge"

# Path to our company document
DATA_PATH = "data/company_info.txt"

# How many characters per chunk — we split the big doc into pieces
# 500 chars is a good balance: focused enough, but contains enough context
CHUNK_SIZE = 500

# How many characters overlap between chunks
# This prevents cutting a sentence in half at a chunk boundary
CHUNK_OVERLAP = 50


# ── Step 1: Load the document ────────────────────────────────────────
def load_document(path: str) -> str:
    """
    Reads the company info text file and returns it as a string.
    Developer provides the file path.
    """
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    print(f"✅ Loaded document: {len(content)} characters")
    return content


# ── Step 2: Split into chunks ────────────────────────────────────────
def split_into_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Splits a long text into smaller overlapping chunks.

    Why overlap? Imagine this sentence is cut across two chunks:
    "Emergency callout fee is €145 per | hour on weekends"
                                        ↑ chunk boundary
    With overlap, both chunks contain the middle part — no info is lost.

    Example:
        text = "ABCDEFGHIJ", chunk_size=4, overlap=1
        chunks = ["ABCD", "DEFG", "GHIJ"]
                        ↑ D overlaps  ↑ G overlaps
    """
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        # Only add if chunk has real content (not just whitespace)
        if chunk.strip():
            chunks.append(chunk)

        # Move forward by chunk_size minus overlap
        # This creates the overlap effect
        start += chunk_size - overlap

    print(f"✅ Split into {len(chunks)} chunks")
    return chunks


# ── Step 3 + 4: Embed and store in ChromaDB ─────────────────────────
def build_knowledge_base(force_rebuild: bool = False):
    """
    Takes the company document, splits it, embeds it, and stores
    everything in ChromaDB.

    force_rebuild=True  → delete existing data and rebuild from scratch
    force_rebuild=False → if data already exists, skip rebuilding

    Developer runs this once (or when docs change).
    """

    # Connect to ChromaDB — stores data in a local folder called 'chroma_db'
    # This folder is created automatically if it doesn't exist
    client = chromadb.PersistentClient(path="./chroma_db")

    # Check if collection already exists and has data
    existing_collections = [c.name for c in client.list_collections()]

    if COLLECTION_NAME in existing_collections and not force_rebuild:
        collection = client.get_collection(COLLECTION_NAME)
        count = collection.count()
        if count > 0:
            print(f"✅ Knowledge base already exists with {count} chunks.")
            print("   (Use force_rebuild=True to rebuild from scratch)")
            return collection

    # If force_rebuild, delete and recreate the collection
    if COLLECTION_NAME in existing_collections:
        client.delete_collection(COLLECTION_NAME)
        print("🔄 Deleted old knowledge base — rebuilding...")

    # Create a fresh collection
    collection = client.create_collection(
        name=COLLECTION_NAME,
        # Cosine similarity: measures the angle between vectors
        # Perfect for semantic search — finds meaning, not just keywords
        metadata={"hnsw:space": "cosine"}
    )

    # Load our company document
    text = load_document(DATA_PATH)

    # Split it into chunks
    chunks = split_into_chunks(text, CHUNK_SIZE, CHUNK_OVERLAP)

    # Load the embedding model
    # This model turns text into a list of 384 numbers (a vector)
    print("⏳ Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    # Convert all chunks to vectors at once
    # encode() returns a numpy array of shape (num_chunks, 384)
    print("⏳ Creating embeddings (converting text to vectors)...")
    embeddings = model.encode(chunks, show_progress_bar=True)

    # Store everything in ChromaDB
    # Each chunk needs: an ID, the text, and its vector
    print("⏳ Storing in ChromaDB...")
    collection.add(
        ids=[f"chunk_{i}" for i in range(len(chunks))],  # unique IDs
        documents=chunks,       # the actual text chunks
        embeddings=embeddings.tolist()  # the vectors
    )

    print(f"✅ Knowledge base built! {len(chunks)} chunks stored.")
    return collection


# ── Step 5: Search the knowledge base ───────────────────────────────
def search_knowledge_base(user_question: str, n_results: int = 3) -> str:
    """
    Given a question from the user, finds the most relevant chunks
    from the company knowledge base.

    How it works:
    1. Convert the user's question into a vector
    2. Find the chunks whose vectors are closest to the question vector
    3. Return those chunks as a single string

    This string will be sent to Groq as context so the assistant
    can answer accurately using real company information.
    """

    # Connect to the existing ChromaDB
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_collection(COLLECTION_NAME)

    # Convert the user's question to a vector
    model = SentenceTransformer(EMBEDDING_MODEL)
    question_vector = model.encode([user_question]).tolist()

    # Search for the closest chunks
    results = collection.query(
        query_embeddings=question_vector,
        n_results=n_results  # return top 3 most relevant chunks
    )

    # results['documents'] is a list of lists — flatten it
    # Example: [["chunk text 1", "chunk text 2", "chunk text 3"]]
    chunks_found = results['documents'][0]

    # Join them into one context string
    context = "\n\n---\n\n".join(chunks_found)
    return context


# ── Run this file directly to build the knowledge base ───────────────
if __name__ == "__main__":
    print("=== Building Müller Elektrotechnik Knowledge Base ===\n")
    build_knowledge_base(force_rebuild=True)
    print("\n=== Testing Search ===\n")

    # Test questions — simulating what a user might ask
    test_questions = [
        "What are your opening hours?",
        "How much does an EV charging station installation cost?",
        "Do you offer emergency service?",
    ]

    for question in test_questions:
        print(f"\nUser question: '{question}'")
        print("Relevant context found:")
        print("-" * 40)
        context = search_knowledge_base(question)
        print(context[:300] + "...")  # print first 300 chars
        print("-" * 40)