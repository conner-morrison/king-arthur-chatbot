import numpy as np
import re

try:
    from agent import config
except ImportError:
    import config

# Allowed Mongo fields and operators for safe query generation.
ALLOWED_MONGO_FIELDS = {"name", "price", "species", "tags", "rating", "product_number", "category", "type", "flavor", "collection", "dietary"}
ALLOWED_OPS = {"regex", "eq", "lte", "gte", "in"}
MONGO_FIELDS_LIST = sorted(ALLOWED_MONGO_FIELDS)

# Schema: field name -> (data type, allowed ops, short description). Used in prompts so the LLM generates valid filters.
MONGO_SCHEMA = {
    "name": ("string", ["regex", "eq"], "Product title; use regex for partial/text match, eq for exact."),
    "price": ("number", ["eq", "lte", "gte"], "Product price (e.g. 6.95). Use lte/gte for under/over X."),
    "rating": ("number", ["eq", "lte", "gte"], "Numeric rating (e.g. 4.5). Use lte/gte for min/max rating."),
    "product_number": ("string", ["eq", "in"], "SKU/product ID. Use eq for exact, in with array for multiple."),
    "species": ("array of strings", ["eq", "in"], "Primary category. To match 'is Mix' use op 'in' with value [\"Mix\"]."),
    "tags": ("array of strings", ["eq", "in"], "Badges (New, Best Seller, Sale). Use 'in' with value [\"tag1\", \"tag2\"]."),
    "category": ("array of strings", ["eq", "in"], "Category labels. Use 'in' with value [\"CategoryName\"] to match."),
    "type": ("array of strings", ["eq", "in"], "Product type (e.g. Scones, Bread, Cake & Pie, Muffins & Quick Bread, Cookies & Bars). Do NOT use 'Mix' — use name regex 'mix' to find mixes by name."),
    "flavor": ("array of strings", ["eq", "in"], "Flavor tags. Use 'in' with value [\"flavor\"] or array."),
    "collection": ("array of strings", ["eq", "in"], "Collection name(s). Use 'in' with value [\"CollectionName\"]."),
    "dietary": ("array of strings", ["eq", "in"], "Dietary labels (Gluten-Free, Kosher). Use 'in' with value [\"Gluten-Free\"] or array."),
}


def _format_mongo_schema_for_prompt():
    """Return a string describing the MongoDB schema for use in LLM prompts."""
    lines = []
    for field in MONGO_FIELDS_LIST:
        if field not in MONGO_SCHEMA:
            continue
        typ, ops, desc = MONGO_SCHEMA[field]
        lines.append(f"  - {field}: {typ} — ops: {', '.join(ops)}. {desc}")
    return "\n".join(lines) if lines else "  (no schema)"
# Max documents to return for "show all" style queries (e.g. "list all 123 products").
MAX_MONGO_LIMIT = 5000
# Max similar items to return from vector search (1 to this value).
MAX_VECTOR_TOP_K = 50
# Defaults when LLM/spec omits limit or top_k (single place to change behavior).
DEFAULT_MONGO_LIMIT = 10
DEFAULT_VECTOR_TOP_K = 5

# Safe plan when LLM fails or returns invalid JSON.
_PLAN_DEFAULT = {"out_of_scope": False, "needs_clarification": False, "needs_mongo": False, "needs_vector": True, "mongo_filters": {}, "semantic_query": "", "vector_top_k": DEFAULT_VECTOR_TOP_K}


def _build_safe_mongo_query(spec: dict):
    """
    Build a Mongo query from a spec. Only allowed fields and ops are applied.
    spec: {"filters": [{"field": "name", "op": "regex", "value": "scone"}, ...], "sort": "price", "sort_asc": true, "limit": 5}
    """
    filters = spec.get("filters")
    if not isinstance(filters, list):
        return {}, None, DEFAULT_MONGO_LIMIT

    conditions = []
    for f in filters:
        if not isinstance(f, dict):
            continue
        field = f.get("field")
        op = f.get("op")
        value = f.get("value")
        if field not in ALLOWED_MONGO_FIELDS or op not in ALLOWED_OPS:
            continue
        if op == "regex" and field == "name":
            if isinstance(value, str):
                conditions.append({"name": {"$regex": re.escape(value), "$options": "i"}})
        elif op == "eq":
            conditions.append({field: value})
        elif op == "lte":
            try:
                conditions.append({field: {"$lte": float(value)}})
            except (TypeError, ValueError):
                pass
        elif op == "gte":
            try:
                conditions.append({field: {"$gte": float(value)}})
            except (TypeError, ValueError):
                pass
        elif op == "in":
            if isinstance(value, list):
                conditions.append({field: {"$in": value}})

    query = {"$and": conditions} if conditions else {}
    sort_field = spec.get("sort") if spec.get("sort") in ALLOWED_MONGO_FIELDS else None
    sort_asc = bool(spec.get("sort_asc", True))
    try:
        limit = max(1, int(spec.get("limit", DEFAULT_MONGO_LIMIT)))
        limit = min(MAX_MONGO_LIMIT, limit)
    except (TypeError, ValueError):
        limit = DEFAULT_MONGO_LIMIT
    return query, ([(sort_field, 1 if sort_asc else -1)] if sort_field else None), limit


# =========================
# 1. ANALYZE NODE
# =========================
def _format_history_for_prompt(history: list) -> str:
    """Format conversation history for inclusion in a prompt."""
    if not history:
        return ""
    lines = []
    for turn in history[-20:]:  # last 20 turns
        role = turn.get("role", "user")
        content = (turn.get("content") or "").strip()
        if not content:
            continue
        label = "User" if role == "user" else "Assistant"
        lines.append(f"{label}: {content}")
    if not lines:
        return ""
    return "Previous conversation:\n" + "\n".join(lines) + "\n\n"


def analyze_node(state):
    query = (state.get("query") or "").strip()
    history = state.get("conversation_history") or []

    # Step 1: Reveal user's real intention from question + history (no hardcoded rules).
    # Code override: dismissive/acknowledgment phrases → out_of_scope (do not ask for clarification).
    _q = (query or "").lower().strip()
    _dismissive = any(
        phrase in _q
        for phrase in (
            "go away", "got it", "i got it", "never mind", "nevermind", "dismiss",
            "i'm done", "im done", "that's all", "thats all", "no thanks", "no thank you",
            "forget it", "never mind", "cancel", "stop", "leave me alone",
        )
    )
    if _dismissive:
        plan = dict(_PLAN_DEFAULT)
        plan["out_of_scope"] = True
        plan["needs_clarification"] = False
        plan["needs_mongo"] = False
        plan["needs_vector"] = False
        return {"plan": plan}

    history_block = _format_history_for_prompt(history)
    intention_prompt = (
        history_block
        + "Latest user message: "
        + query
        + "\n\n"
        + "We are a baking product catalog assistant. "
        "From the conversation and the latest user message above, state the user's real intention in one clear, specific sentence. "
        "If the latest message is too vague or ambiguous to act on (e.g. no concrete topic, no way to know what to search for), reply with exactly: VAGUE\n"
        "If the message is not about our baking product catalog at all (off-topic, personal, general knowledge), or the user is dismissing/acknowledging (e.g. 'I got it', 'go away', 'never mind', 'no thanks'), reply with exactly: OUT_OF_SCOPE\n"
        "Otherwise reply with only the clarified intention—one sentence, no prefix, no explanation."
    )
    try:
        res = config.client.chat.completions.create(
            model=config.CHAT_MODEL,
            messages=[{"role": "user", "content": intention_prompt}],
        )
        intention_text = (res.choices[0].message.content or "").strip()
    except Exception:
        intention_text = query

    intention_upper = intention_text.upper()
    if intention_upper.startswith("VAGUE"):
        plan = dict(_PLAN_DEFAULT)
        plan["out_of_scope"] = False
        plan["needs_clarification"] = True
        plan["needs_mongo"] = False
        plan["needs_vector"] = False
        return {"plan": plan}
    if intention_upper.startswith("OUT_OF_SCOPE"):
        plan = dict(_PLAN_DEFAULT)
        plan["out_of_scope"] = True
        plan["needs_clarification"] = False
        plan["needs_mongo"] = False
        plan["needs_vector"] = False
        return {"plan": plan}

    resolved_query = intention_text

    # Override: "new products" is not vague — we have a "New" tag; ensure we search.
    q_lower = resolved_query.lower()
    if re.search(r"\bnew\s+product|list\s+of\s+new|what'?s\s+new|show\s+new\s", q_lower) or q_lower in ("new products", "new product", "list new products"):
        pass  # resolved_query stays; plan will use needs_mongo below

    # Step 2: Decide search method(s) from the resolved intention (template only for mongo/vector choice, not for vague/scope).
    mongo_fields = ", ".join(MONGO_FIELDS_LIST)
    plan_prompt = f"""
Choose the search method(s) that will best answer the following intention. We have a baking product catalog (MongoDB with fields: {mongo_fields}) and a vector search over product descriptions.

**MongoDB** — Use for: counts, "how many?", filters by price/name/rating/category/type/flavor/collection/dietary/species/tags, sort by price or rating, "cheapest", "under $X", "list all", "new products" (tag "New").
**Vector search** — Use for: recommendations, "good for X", "similar to Y", "for beginners", meaning/similarity.
**Both** — Use when the intention has both concrete filters (e.g. price) and a semantic part (e.g. "good for body building").

Set "vector_top_k" (1–50) for how many similar items to return when using vector search. Use 5–10 for "a few" or "list several"; use {DEFAULT_VECTOR_TOP_K} if unsure.

Resolved user intention: {resolved_query}

Return JSON only:
{{"needs_mongo": true or false, "needs_vector": true or false, "semantic_query": "phrase for vector search when needs_vector is true", "vector_top_k": number}}
"""
    try:
        raw = config.llm_json(plan_prompt)
        needs_mongo = bool(raw.get("needs_mongo", False))
        needs_vector = bool(raw.get("needs_vector", True))
        top_k = DEFAULT_VECTOR_TOP_K
        try:
            top_k = max(1, min(MAX_VECTOR_TOP_K, int(raw.get("vector_top_k", DEFAULT_VECTOR_TOP_K))))
        except (TypeError, ValueError):
            pass
        semantic_query = str(raw.get("semantic_query", resolved_query)).strip() or resolved_query
        if re.search(r"\bnew\s+product|list\s+of\s+new|what'?s\s+new|show\s+new\s", resolved_query.lower()) or resolved_query.lower() in ("new products", "new product", "list new products"):
            needs_mongo = True
        plan = {
            "out_of_scope": False,
            "needs_clarification": False,
            "needs_mongo": needs_mongo,
            "needs_vector": needs_vector,
            "mongo_filters": {},
            "semantic_query": semantic_query,
            "vector_top_k": top_k,
            "resolved_query": resolved_query,
        }
    except (TypeError, ValueError, KeyError):
        plan = dict(_PLAN_DEFAULT)
        plan["semantic_query"] = resolved_query
        plan["resolved_query"] = resolved_query
    return {"plan": plan}

# =========================
# 2. MONGO QUERY NODE (safe spec only)
# =========================
def mongo_query_node(state):
    plan = state.get("plan") or {}
    if not plan.get("needs_mongo"):
        return {"mongo_query": {}}

    query = plan.get("resolved_query") or state.get("query") or ""
    schema_text = _format_mongo_schema_for_prompt()
    prompt = f"""
Build a MongoDB query spec for this question.

**Database schema (field, type, allowed ops, and how to use):**
{schema_text}

**When to use empty filters vs name regex "mix" vs tags "New":**
- **Empty filters** (filters: []): When the user asks about **all** products — e.g. "how many products?", "list all products", "show everything", "total number of products". No filter = entire catalog.
- **Highest / top / cheapest / supreme** (filters: [], sort: "rating" or "price", sort_asc: false for rating/best, true for price/cheapest, return_all_tied_for_top: true): When the user asks **which product has the highest rating**, **top rated**, **cheapest**, **best**, or **supreme** — use empty filters, sort by the relevant field, use a high limit (e.g. 5000), and set **"return_all_tied_for_top": true** so the app returns every product that shares the top value (e.g. all tied for highest rating). Do NOT use limit 1.
- **Name regex "mix"** (field: "name", op: "regex", value: "mix"): When the user asks specifically about **mixes** — e.g. "how many mixes?", "list mixes", "show me mixes", "cheapest mix". The "type" field does not contain "Mix"; use name regex to match product names containing "mix".
- **Tags "New"** (field: "tags", op: "in", value: ["New"]): When the user asks for **new products** — e.g. "Give me a list of new products", "show new items", "what's new". Use this filter to return only products with the "New" badge.

Rules:
- Use only the fields and ops listed above. For each filter, "value" must match the field type: number for price/rating, string for name/product_number, string or array of strings for array fields (use "in" with an array to match any of several values).
- "regex" is only valid for field "name"; value must be a string.
- Sort: use "sort" (one of the schema field names or null) and "sort_asc": true/false. Only numeric fields (price, rating) are sortable.
- Limit: If the user asks **"how many?"** or **"count of"** or **"total number of"**, use a high limit (e.g. 5000). If they want **all** products, use a high limit (e.g. 5000). Otherwise use 5–20. If you omit "limit", we use {DEFAULT_MONGO_LIMIT}.

User question: {query}

Return JSON only. Include "return_all_tied_for_top": true only for "highest rating" / "cheapest" / "top" style questions. E.g.:
{{"filters": [], "sort": "price", "sort_asc": true, "limit": 5000}}
{{"filters": [], "sort": "rating", "sort_asc": false, "limit": 5000, "return_all_tied_for_top": true}}
{{"filters": [{{"field": "name", "op": "regex", "value": "scone"}}, {{"field": "price", "op": "lte", "value": 10}}], "sort": "price", "sort_asc": true, "limit": 5}}
{{"filters": [{{"field": "type", "op": "in", "value": ["Scones", "Bread"]}}], "sort": "rating", "sort_asc": false, "limit": 10}}
"""
    try:
        raw = config.llm_json(prompt)
        spec = raw if isinstance(raw, dict) else {}
        limit_val = spec.get("limit", DEFAULT_MONGO_LIMIT)
        try:
            limit_val = max(1, int(limit_val))
            limit_val = min(MAX_MONGO_LIMIT, limit_val)
        except (TypeError, ValueError):
            limit_val = DEFAULT_MONGO_LIMIT
        filter_to_tied = bool(spec.get("return_all_tied_for_top"))
        mongo_query = {"spec": spec, "limit": limit_val, "filter_to_tied_for_top": filter_to_tied}
    except (TypeError, ValueError, KeyError):
        mongo_query = {"spec": {}, "limit": DEFAULT_MONGO_LIMIT}
    return {"mongo_query": mongo_query}

# =========================
# 3. VECTOR QUERY NODE (LLM refines intent → semantic query + top_k)
# =========================
def vector_query_node(state):
    plan = state.get("plan") or {}
    if not plan.get("needs_vector"):
        return {"vector_query": {}}

    query = (plan.get("resolved_query") or state.get("query") or "").strip()
    plan_hint = (plan.get("semantic_query") or query).strip()
    prompt = f"""
The user asked a question that we will answer using a similarity search over product descriptions (baking mixes, etc.). Your job is to infer their real intention and produce the best search request.

User question: {query}

We need two things for the search:
1. **semantic_query**: A short search phrase (one sentence or a few keywords) that best captures what the user is looking for. This text will be used to find products that are similar in meaning. Write it as if you were typing the ideal query into a "find similar" search box — focus on intent (e.g. "mixes for bread baking", "alternatives to scone mix", "gluten-free baking mix", "easy beginner mix").
2. **vector_top_k**: How many similar products to return (1–50). Use a small number (1–3) for "recommend one" or "give me one option"; 5–10 for "a few alternatives"; 10–20 for "list several" or "show me options". If unclear, use {DEFAULT_VECTOR_TOP_K}.

Return JSON only:
{{"semantic_query": "your refined search phrase here", "vector_top_k": number}}
"""
    try:
        raw = config.llm_json(prompt)
        semantic = (raw.get("semantic_query") or plan_hint or query or "baking mix").strip() or "baking mix"
        try:
            top_k = max(1, min(MAX_VECTOR_TOP_K, int(raw.get("vector_top_k", DEFAULT_VECTOR_TOP_K))))
        except (TypeError, ValueError):
            top_k = max(1, min(MAX_VECTOR_TOP_K, int(plan.get("vector_top_k", DEFAULT_VECTOR_TOP_K))))
    except (TypeError, ValueError, KeyError):
        semantic = plan_hint or query or "baking mix"
        top_k = max(1, min(MAX_VECTOR_TOP_K, int(plan.get("vector_top_k", DEFAULT_VECTOR_TOP_K))))
    vector_query = {"query": semantic, "top_k": top_k}
    return {"vector_query": vector_query}

# =========================
# 4. MONGO NODE (safe query from spec)
# =========================
def mongo_node(state):
    plan = state.get("plan") or {}
    if not plan.get("needs_mongo"):
        return {"mongo_results": []}

    mq = state.get("mongo_query") or {}
    spec = mq.get("spec") if isinstance(mq.get("spec"), dict) else {}
    filter_to_tied = mq.get("filter_to_tied_for_top", False)

    query, sort_list, _ = _build_safe_mongo_query(spec)
    # No limit when fetching: get full set so we can count and show 5 or all per user intent.
    limit = MAX_MONGO_LIMIT

    try:
        cursor = config.collection.find(query).limit(limit)
        if sort_list:
            cursor = cursor.sort(sort_list)
        results = list(cursor)
        if filter_to_tied and sort_list and results:
            sort_field = sort_list[0][0]
            top_val = results[0].get(sort_field)
            results = [r for r in results if r.get(sort_field) == top_val]
        return {"mongo_results": results}
    except Exception:
        return {"mongo_results": []}

# =========================
# 5. VECTOR NODE
# =========================
def vector_node(state):
    plan = state.get("plan") or {}
    if not plan.get("needs_vector"):
        return {"vector_results": []}

    vq = state.get("vector_query") or {}
    query_text = (vq.get("query") or "").strip()
    top_k = min(MAX_VECTOR_TOP_K, max(1, int(vq.get("top_k", DEFAULT_VECTOR_TOP_K))))
    if not query_text:
        return {"vector_results": []}

    try:
        emb = config.embed(query_text)
        vec = np.array([emb]).astype("float32")
        _, I = config.index.search(vec, top_k)
        results = [config.metadata[i] for i in I[0] if i < len(config.metadata)]
    except Exception:
        results = []
    return {"vector_results": results}

# =========================
# 6. MERGE NODE (prefer full Mongo docs; re-fetch metadata-only by name)
# When both mongo and vector were used: intersect so results satisfy BOTH (e.g. under $90 AND good for body building).
# =========================
def merge_node(state):
    plan = state.get("plan") or {}
    mongo_results = state.get("mongo_results") or []
    vector_results = state.get("vector_results") or []
    both_used = plan.get("needs_mongo") and plan.get("needs_vector")
    mongo_names_set = {item.get("name") for item in mongo_results if isinstance(item, dict) and item.get("name")}
    mongo_names_ordered = [item.get("name") for item in mongo_results if isinstance(item, dict) and item.get("name")]
    vector_names_ordered = [item.get("name") for item in vector_results if isinstance(item, dict) and item.get("name")]

    if both_used and mongo_names_set and vector_names_ordered:
        # Intersection: only items in BOTH (e.g. under $90 AND good for body building). Keep vector order (relevance).
        keep_names = [n for n in vector_names_ordered if n in mongo_names_set]
    else:
        # Union: mongo list first (in mongo order), then vector-only in vector order.
        keep_names = mongo_names_ordered + [n for n in vector_names_ordered if n not in mongo_names_set]

    combined = {}
    for item in mongo_results:
        key = item.get("name") if isinstance(item, dict) else None
        if key and key in keep_names:
            combined[key] = item
    for item in vector_results:
        key = item.get("name") if isinstance(item, dict) else None
        if not key or key in combined or key not in keep_names:
            continue
        try:
            full = config.collection.find_one({"name": key})
            if full:
                combined[key] = full
            else:
                combined[key] = item
        except Exception:
            combined[key] = item
    final_results = [combined[n] for n in keep_names if n in combined]
    return {"final_results": final_results}

# Max product docs to include in the answer prompt (avoids token overflow when showing "all").
MAX_RESULTS_IN_ANSWER_PROMPT = 50
# Default number to show when total > 5 and user did not ask for the full list.
DEFAULT_LIST_CAP = 5

def _user_asked_for_all(query: str, plan: dict) -> bool:
    """True if the user's intent is to see the full list (e.g. 'show all', 'list all')."""
    text = ((plan.get("resolved_query") or query) or "").lower()
    return any(
        phrase in text
        for phrase in (
            "all product", "all of them", "entire list", "every one",
            "full list", "list all", "show all", "show everything",
            "the whole list", "whole list", "everything",
        )
    )

# =========================
# 7. ANSWER NODE (use quality feedback on retry)
# =========================
def answer_node(state):
    query = state.get("query") or ""
    results = state.get("final_results") or []
    plan = state.get("plan") or {}
    quality = state.get("quality") or {}
    retries = state.get("retries", 0)
    feedback = quality.get("reason", "").strip() if retries > 0 else ""

    # Edge case: out-of-scope or needs clarification — respond without search results.
    if plan.get("out_of_scope") or plan.get("needs_clarification"):
        if plan.get("out_of_scope"):
            prompt = """You are a shopping assistant for a baking product website. Your role is to help users research products and assist with shopping (mixes, prices, recommendations, filters). You do not handle general knowledge, personal topics, or off-topic requests.

The user said something that is not about researching or shopping on this site (e.g. off-topic, dismissive like "I got it go away", or personal). Reply naturally and briefly in character: acknowledge their message and stay helpful for when they want product or shopping help. Do not use a fixed template; respond in your own words as a friendly shopping assistant."""
        else:
            prompt = "The user's question is too vague to search. Reply in one short sentence asking them to be more specific, with an example, e.g. 'Could you be more specific? For example: cheapest mix, mixes under $10, or recommendations for bread.'"
        prompt = f"{prompt}\n\nUser said: {query}\n\nReply briefly:"
        try:
            res = config.client.chat.completions.create(
                model=config.CHAT_MODEL,
                messages=[{"role": "user", "content": prompt}],
            )
            answer = (res.choices[0].message.content or "").strip()
        except Exception:
            answer = "I'm here to help with product research and shopping. Ask me about mixes, prices, or recommendations anytime."
        return {"answer": answer}

    # Normal path: answer from results. Count is the full number satisfying the request.
    total = len(results)
    show_all = _user_asked_for_all(query, plan)

    if total == 0:
        results_to_show = []
        results_note = "No products matched."
    elif total > DEFAULT_LIST_CAP and not show_all:
        results_to_show = results[:DEFAULT_LIST_CAP]
        results_note = f"Total: {total} product(s) match. Showing {DEFAULT_LIST_CAP} below. Do NOT say 'feel free to ask' or 'ask to see the full list' — the app shows a 'Show all' button for the full list. Just state the total and that you are showing the first {DEFAULT_LIST_CAP}."
    elif total > MAX_RESULTS_IN_ANSWER_PROMPT:
        results_to_show = results[:MAX_RESULTS_IN_ANSWER_PROMPT]
        results_note = f"Total: {total} product(s). Showing the first {MAX_RESULTS_IN_ANSWER_PROMPT} below (token limit)."
    else:
        results_to_show = results
        results_note = f"Total: {total} product(s)."

    prompt = f"""
User query: {query}

{results_note}
Results (list of products, if any):
{results_to_show}
"""
    if plan.get("needs_mongo") and plan.get("needs_vector") and total > 0:
        prompt += """
Note: These results are products that matched BOTH the filter criteria (e.g. price) AND the semantic search (e.g. "good for X"). Mention that when answering.
"""
    if feedback:
        prompt += f"""

The previous answer was rejected. Reason: {feedback}
Write an improved answer.
"""
    else:
        prompt += """

Write a helpful, accurate answer based only on the results above.
"""

    try:
        res = config.client.chat.completions.create(
            model=config.CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
        )
        answer = (res.choices[0].message.content or "").strip()
    except Exception:
        answer = "I couldn't generate an answer right now. Please try again."
    return {"answer": answer}

# Max number of retries (1 = try once more after first answer, then stop).
MAX_ANSWER_RETRIES = 1

# =========================
# 8. QUALITY NODE
# =========================
_QUALITY_DEFAULT = {"is_good": True, "reason": "", "retry": False}


def quality_node(state):
    query = state.get("query") or ""
    answer = state.get("answer") or ""
    prompt = f"""
You evaluate whether an assistant's answer is good enough for a product Q&A system.

Query: {query}
Answer to evaluate: {answer}

Check: Is the answer helpful, accurate, and based on the search results? Does it avoid making up products or facts? If the user asked for a count or list, does the answer reflect that?

Return JSON only:
{{
  "is_good": true/false,
  "reason": "brief reason if not good, or empty string",
  "retry": true/false
}}
Set "retry": true only if the answer is clearly wrong or missing the point and a single retry might fix it. Otherwise set "retry": false and we will show the answer as-is.
"""
    try:
        raw = config.llm_json(prompt)
        quality = {
            "is_good": bool(raw.get("is_good", True)),
            "reason": str(raw.get("reason", "")),
            "retry": bool(raw.get("retry", False)),
        }
    except (TypeError, ValueError, KeyError):
        quality = dict(_QUALITY_DEFAULT)
    return {"quality": quality}


# =========================
# RETRY LOGIC
# =========================
def should_retry(state):
    quality = state.get("quality") or {}
    retries = state.get("retries", 0)
    # Allow at most MAX_ANSWER_RETRIES retries (1 = one retry, then stop and output).
    if quality.get("retry") and retries < MAX_ANSWER_RETRIES:
        state["retries"] = retries + 1
        return "retry"
    return "end"
