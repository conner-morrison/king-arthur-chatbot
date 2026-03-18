# embedding_pipeline.py

import os

from dotenv import load_dotenv

# Load .env from project root (parent of vectorstore/)
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from pymongo import MongoClient
from openai import OpenAI
import faiss
import numpy as np
import json

# =========================
# CONFIG
# =========================
MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "baking"
COLLECTION_NAME = "products"

EMBED_MODEL = "text-embedding-3-small"
VECTOR_DIM = 1536

INDEX_FILE = "faiss.index"
METADATA_FILE = "metadata.json"

# =========================
# INIT
# =========================
client = MongoClient(MONGO_URI)
db = client[DB_NAME]
collection = db[COLLECTION_NAME]

openai_client = OpenAI()

# =========================
# STEP 1: BUILD SEMANTIC TEXT
# =========================
def build_semantic_text(product):
    return f"""
Product: {product.get('name')}

Description:
{product.get('description')}

Ingredients:
{product.get('ingredients')}

Details:
{product.get('details')}

Specs:
{product.get('specs')}

Category:
{product.get('category')}

Type:
{product.get('type')}

Flavor:
{product.get('flavor')}

Collection:
{product.get('collection')}

Dietary:
{product.get('dietary')}

Species:
{product.get('species')}

Related:
You may also like: {", ".join(product.get("you_may_also_like", []))}
Bakers also bought: {", ".join(product.get("also_bought", []))}
"""

# =========================
# STEP 2: CREATE EMBEDDING
# =========================
def create_embedding(text):
    response = openai_client.embeddings.create(
        model=EMBED_MODEL,
        input=text
    )
    return response.data[0].embedding

# =========================
# STEP 3: BUILD VECTOR STORE
# =========================
def build_vector_store():
    products = list(collection.find())

    index = faiss.IndexFlatL2(VECTOR_DIM)
    metadata = []

    print(f"Processing {len(products)} products...\n")

    for i, product in enumerate(products):
        try:
            text = build_semantic_text(product)
            embedding = create_embedding(text)

            vector = np.array([embedding]).astype("float32")
            index.add(vector)

            metadata.append({
                "name": product.get("name"),
                "price": product.get("price"),
                "rating": product.get("rating"),
                "review_count": product.get("review_count"),
                "product_number": product.get("product_number"),
                "url": product.get("url"),
                "id": product.get("id")
            })

            print(f"[{i+1}] Embedded: {product.get('name')}")

        except Exception as e:
            print(f"Error: {product.get('name')} -> {e}")

    # Save index
    faiss.write_index(index, INDEX_FILE)

    # Save metadata
    with open(METADATA_FILE, "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n✅ Vector store built successfully!")

if __name__ == "__main__":

    build_vector_store()