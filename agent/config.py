"""
Agent config: clients and data. Load .env from project root for overrides.
"""
import os
import json

from dotenv import load_dotenv

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
load_dotenv(os.path.join(_ROOT, ".env"))

from pymongo import MongoClient
from openai import OpenAI
import faiss

# Clients & data
client = OpenAI()
mongo_client = MongoClient(os.getenv("MONGODB_URI", "mongodb://localhost:27017/"), serverSelectionTimeoutMS=5000)
db = mongo_client[os.getenv("DB_NAME", "baking")]
collection = db[os.getenv("COLLECTION_NAME", "products")]

index = faiss.read_index(os.path.join(_ROOT, "faiss.index"))
with open(os.path.join(_ROOT, "metadata.json"), encoding="utf-8") as f:
    metadata = json.load(f)

# Models
EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"


def llm_json(prompt: str) -> dict:
    res = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    return json.loads(res.choices[0].message.content)


def embed(text: str) -> list:
    res = client.embeddings.create(model=EMBED_MODEL, input=text)
    return res.data[0].embedding
