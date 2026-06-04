# test_setup.py
# Goal: check that all our tools are working before we build anything real

import os
from dotenv import load_dotenv

# Load the .env file so we can read the API key
load_dotenv()

print("=== Testing Setup ===\n")



# Test 2: ChromaDB (our vector database for RAG) 
print("\n2. Testing ChromaDB...")
try:
    import chromadb

    # Create a temporary in-memory database just to test
    client = chromadb.Client()
    collection = client.create_collection("test")
    collection.add(
        documents=["Müller Elektrotechnik is based in Munich"],
        ids=["test1"]
    )
    results = collection.query(query_texts=["Where is Müller?"], n_results=1)
    print(f"    ChromaDB works! Found: {results['documents'][0][0]}")
except Exception as e:
    print(f"    ChromaDB error: {e}")

#  Test 3: Sentence Transformers (turns text into vectors) 
print("\n3. Testing Sentence Transformers (may download model ~90MB first time)...")
try:
    from sentence_transformers import SentenceTransformer

    # model for chatbot-small but enough for now
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embedding = model.encode("Test sentence")
    print(f"    Sentence Transformers works! Vector size: {len(embedding)}")
except Exception as e:
    print(f"    Sentence Transformers error: {e}")

# Test 4: PDF reader 
print("\n4. Testing PDF reader...")
try:
    import pypdf
    print(f"   pypdf works! Version: {pypdf.__version__}")
except Exception as e:
    print(f"    pypdf error: {e}")

#  Test 5: Web scraper 
print("\n5. Testing web scraper...")
try:
    import requests
    from bs4 import BeautifulSoup

    response = requests.get("https://example.com", timeout=5)
    soup = BeautifulSoup(response.text, "html.parser")
    title = soup.find("title").text
    print(f"   Scraper works! Fetched page title: {title}")
except Exception as e:
    print(f"   Scraper error: {e}")

print("\n=== Setup Test Complete ===")
print("If all 5 show  we are ready to build!")