# King Arthur Baking — Product Q&A Agent

A LangGraph-based shopping assistant for the King Arthur Baking product catalog. It answers questions about baking mixes, prices, recommendations, and filters by combining **MongoDB** (exact filters, sort, count) and **FAISS vector search** (semantic similarity).

## Features

- **Chat UI** (Streamlit): Ask questions in natural language; see streaming status, product list, and full answer.
- **Intention handling**: Reveals user intent from query + conversation history; handles dismissive phrases (“I got it go away”) and vague queries without template answers.
- **Dual search**: Mongo for filters (price, rating, tags, category, etc.) and vector for semantic search; results are merged (intersection when both are used).
- **Full list & count**: No artificial limit on fetch; shows total count, then 5 products by default with a **Show all** button that opens paginated full list (10 per page).
- **Product details**: In “Show all” view, click **View details** on any product to see image, description, rating, and link.
- **Supreme queries**: “Highest rating”, “cheapest”, etc. return *all* products tied for the top (no limit of 1).
- **Out-of-scope**: LLM responds in character (shopping assistant) for off-topic or dismissive messages—no fixed template.
- **Stop button**: Cancel a running query and ask a new one.
- **Sidebar**: Workflow diagram (expander), example Q&A from `tested_answer.txt`, and download conversation to file.

## Prerequisites

- **Python 3.10+**
- **MongoDB** (local or remote) with a `products` collection (see Setup).
- **OpenAI API key** (for chat and embeddings).
- **FAISS index** and **metadata.json** (see Vectorstore / data).

## Setup

### 1. Clone and install

```bash
cd king-arthur
pip install -r requirements.txt
```

On Linux, for the workflow diagram in the app:

```bash
sudo apt install graphviz
```

### 2. Environment

Create a `.env` in the project root:

```env
OPENAI_API_KEY=your_openai_api_key
MONGODB_URI=mongodb://localhost:27017/
DB_NAME=baking
COLLECTION_NAME=products
```

- `MONGODB_URI`: MongoDB connection string (default: `mongodb://localhost:27017/`).
- `DB_NAME` / `COLLECTION_NAME`: Database and collection for products (defaults: `baking`, `products`).

### 3. Data

You need:

- **MongoDB**: Populated `products` collection with documents that include at least: `name`, `price`, and optionally `rating`, `description`, `image`, `url`, `category`, `type`, `tags`, etc. (The project includes a scraper for King Arthur product pages if you want to build this yourself.)
- **Vector search**: In the project root:
  - `faiss.index` — FAISS index built from product embeddings.
  - `metadata.json` — Product metadata list aligned with the index.

If you already have a built index and metadata, place them in the project root. Otherwise, use the `vectorstore/` embedding pipeline (and optionally the scraper) to generate them from your MongoDB data.

## Run

### To run program (in order)

1. **Scrape product pages** (populates MongoDB):
   ```bash
   python scraper/item_page_scrapper.py
   ```

2. **Build vector index** (FAISS + metadata from MongoDB):
   ```bash
   python vectorstore/embedding.py
   ```

3. **Save sample Q&A** (run agent on `sample_question.txt` → `tested_answer.txt`):
   ```bash
   python main.py
   ```

4. **Start the chat app**:
   ```bash
   streamlit run app.py
   ```

Then open the URL shown in the terminal (e.g. `http://localhost:8501`).

### Chat app (Streamlit)

```bash
streamlit run app.py
```

### Batch run (CLI)

Run all questions from `sample_question.txt` and write answers to `tested_answer.txt`:

```bash
python main.py
```

### Test agent (single query, with plan and node outputs)

```bash
python test.py
```

## Project structure

```
king-arthur/
├── app.py              # Streamlit chat UI (sidebar + chat + streaming + Stop + Show all)
├── main.py             # Batch: sample_question.txt → tested_answer.txt
├── test.py             # Single-query test with plan and node outputs
├── agent/
│   ├── graph.py        # LangGraph: analyze → mongo_query / vector_query → mongo / vector → merge → answer → quality
│   ├── state.py       # AgentState, initial_state (query, conversation_history, …)
│   ├── nodes.py       # analyze, mongo_query, vector_query, mongo, vector, merge, answer, quality
│   └── config.py      # OpenAI, Mongo, FAISS index, metadata, CHAT_MODEL, EMBED_MODEL
├── vectorstore/
│   └── embedding.py   # Build embeddings and FAISS index from Mongo
├── metadata.json      # Product metadata for vector search (must exist)
├── faiss.index        # FAISS index file (must exist)
├── sample_question.txt
├── tested_answer.txt  # Written by main.py
├── requirements.txt
└── README.md
```

## Workflow (high level)

1. **analyze** — From query + conversation history, reveal intention; dismissive → out_of_scope; VAGUE → needs_clarification; else resolved_query for search.
2. **mongo_query** / **vector_query** — Build Mongo spec (filters, sort, return_all_tied_for_top) and vector semantic query + top_k (in parallel).
3. **mongo** / **vector** — Run MongoDB find (full list; filter to tied-for-top when “supreme”) and FAISS search (in parallel).
4. **merge** — Intersection when both paths used, else union.
5. **answer** — Out-of-scope / needs_clarification → LLM reply; else show total, 5 or full list (by intent), with “Show all” + pagination in the app.
6. **quality** — Optional one retry with feedback.

## License

Use and modify as needed for your environment.
