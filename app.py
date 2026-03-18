"""
Streamlit chat app for the product Q&A agent.
- Continuous chat (GPT-style) with conversation history in session.
- Sidebar: workflow diagram, example Q&A from tested_answer.txt.
- Option to save conversation to a file.
- Status: "Thinking..." then "Just wait a moment. It will take a long time..." after 4s.
- Products shown as soon as available; then answer when ready.
"""
import os
import re
import threading
import time
from datetime import datetime, timedelta

import streamlit as st

from dotenv import load_dotenv
load_dotenv()

LONG_WAIT_SECONDS = 4


# Paths
ROOT = os.path.dirname(os.path.abspath(__file__))
TESTED_ANSWER_PATH = os.path.join(ROOT, "tested_answer.txt")


def get_agent():
    """Load the compiled agent and initial state."""
    try:
        from agent.state import initial_state
        from agent.graph import app
        return app, initial_state
    except ImportError:
        return None, None


def get_product_by_name(name: str):
    """Fetch full product document from MongoDB by name. Returns None if not found or on error."""
    try:
        from agent import config
        return config.collection.find_one({"name": name})
    except Exception:
        return None


def run_agent(query: str) -> str:
    """Run the agent for one query; return the final answer (blocking)."""
    app, initial_state = get_agent()
    if app is None or initial_state is None:
        return "Agent not available. Check dependencies and config."
    try:
        state = app.invoke(initial_state(query))
        return (state.get("answer") or "").strip() or "No answer generated."
    except Exception as e:
        return f"Error: {e}"


def stream_agent_and_show(
    prompt: str,
    status_placeholder,
    products_placeholder,
    answer_placeholder,
    long_message_shown: list,
) -> tuple[str, list]:
    """
    Run the agent with stream; update status after 4s, show products when merge is done, then answer.
    long_message_shown: mutable list [bool] - set to True after showing long wait message.
    Returns (final_answer_text, products_list) for saving to history.
    """
    app, initial_state = get_agent()
    if app is None or initial_state is None:
        msg = "Agent not available. Check dependencies and config."
        answer_placeholder.markdown(msg)
        return msg, []

    def set_long_message():
        time.sleep(LONG_WAIT_SECONDS)
        long_message_shown[0] = True

    timer_thread = threading.Thread(target=set_long_message, daemon=True)
    timer_thread.start()

    final_answer = ""
    products_for_history = []
    try:
        products_shown = False
        for event in app.stream(initial_state(prompt)):
            if long_message_shown[0]:
                status_placeholder.warning("Just wait a moment. It will take a long time...")
                long_message_shown[0] = False
            for node_name, state in event.items():
                if state.get("final_results") and not products_shown:
                    products_shown = True
                    status_placeholder.empty()
                    results = state["final_results"]
                    products_for_history = results
                    if results:
                        products_placeholder.markdown("**Products found:**")
                        for p in results:
                            name = p.get("name") or "?"
                            price = p.get("price")
                            line = f"- **{name}**"
                            if price is not None:
                                line += f" — ${price}"
                            products_placeholder.markdown(line)
                        products_placeholder.markdown("---")
                    status_placeholder.info("Preparing answer...")
                if state.get("answer"):
                    final_answer = (state.get("answer") or "").strip()
        status_placeholder.empty()
        if final_answer:
            answer_placeholder.markdown(final_answer)
        else:
            final_answer = "No answer generated."
            answer_placeholder.markdown(final_answer)
    except Exception as e:
        status_placeholder.empty()
        final_answer = f"Error: {e}"
        answer_placeholder.markdown(final_answer)
    return final_answer, products_for_history


def stream_agent_thread(
    prompt: str,
    stream_state: dict,
    stop_flag: list,
    conversation_history: list | None = None,
) -> None:
    """
    Run the agent stream in a thread; update stream_state (stream_status, stream_products, stream_answer)
    and check stop_flag[0] each iteration. On exit set stream_state.processing=False and pending_*.
    conversation_history: list of {"role": "user"|"assistant", "content": "..."} (previous turns only).
    """
    app, initial_state = get_agent()
    if app is None or initial_state is None:
        stream_state["stream_status"] = ""
        stream_state["stream_answer"] = "Agent not available. Check dependencies and config."
        stream_state["processing"] = False
        stream_state["pending_answer"] = stream_state["stream_answer"]
        stream_state["pending_products"] = []
        return

    long_message_shown = [False]

    def set_long_message():
        time.sleep(LONG_WAIT_SECONDS)
        long_message_shown[0] = True

    timer_thread = threading.Thread(target=set_long_message, daemon=True)
    timer_thread.start()

    final_answer = ""
    products_for_history = []
    products_shown = False
    try:
        state_kw = {"conversation_history": conversation_history or []}
        for event in app.stream(initial_state(prompt, **state_kw)):
            if stop_flag[0]:
                stream_state["stream_status"] = ""
                stream_state["stream_answer"] = "Stopped."
                stream_state["pending_answer"] = "Stopped."
                stream_state["pending_products"] = []
                break
            if long_message_shown[0]:
                stream_state["stream_status"] = "long_wait"
                long_message_shown[0] = False
            for node_name, state in event.items():
                if state.get("final_results") and not products_shown:
                    products_shown = True
                    stream_state["stream_status"] = "preparing"
                    results = state["final_results"]
                    products_for_history = results
                    stream_state["stream_products"] = results
                if state.get("answer"):
                    final_answer = (state.get("answer") or "").strip()
                    stream_state["stream_answer"] = final_answer
        stream_state["stream_status"] = ""
        if not stop_flag[0]:
            if final_answer:
                stream_state["stream_answer"] = final_answer
            else:
                final_answer = "No answer generated."
                stream_state["stream_answer"] = final_answer
            stream_state["pending_answer"] = final_answer
            stream_state["pending_products"] = products_for_history
    except Exception as e:
        stream_state["stream_status"] = ""
        stream_state["stream_answer"] = f"Error: {e}"
        stream_state["pending_answer"] = stream_state["stream_answer"]
        stream_state["pending_products"] = []
    finally:
        stream_state["processing"] = False


def conversation_to_pdf_bytes(messages: list[dict]) -> bytes:
    """Build a PDF from conversation messages; return PDF bytes."""
    try:
        from fpdf import FPDF
    except ImportError:
        return b""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    for msg in messages:
        role = "You" if msg.get("role") == "user" else "Assistant"
        content = (msg.get("content") or "").strip()
        pdf.set_font("Helvetica", "B", size=11)
        pdf.multi_cell(0, 6, f"{role}:", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", size=10)
        pdf.multi_cell(0, 5, content[:8000], new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
    return bytes(pdf.output())


def load_example_qa(path: str) -> list[tuple[str, str]]:
    """Load Question/Answer pairs from tested_answer.txt."""
    if not os.path.isfile(path):
        return []
    pairs = []
    with open(path, encoding="utf-8") as f:
        text = f.read()
    # Split by "Question N:" and then "Answer:" on next line
    blocks = re.split(r"\n(?=Question \d+:\s)", text.strip())
    for block in blocks:
        if not block.strip():
            continue
        m = re.match(r"Question \d+:\s*(.+?)\nAnswer:\s*(.+)", block, re.DOTALL)
        if m:
            q, a = m.group(1).strip(), m.group(2).strip()
            if q or a:
                pairs.append((q, a))
    return pairs


# Graphviz DOT for workflow (rendered when user clicks "Workflow diagram")
WORKFLOW_DOT = """
digraph {
    rankdir=TB;
    node [shape=box, style=rounded, fontname="Helvetica", fontsize=11];
    edge [fontname="Helvetica", fontsize=10];

    start [label="Start", shape=oval];
    end [label="End", shape=oval];

    analyze [label="analyze\\nReveal intention, dismissive/VAGUE/else"];
    mongo_query [label="mongo_query\\nMongo spec, return_all_tied_for_top"];
    vector_query [label="vector_query\\nSemantic query + top_k"];
    mongo [label="mongo\\nFind full list, filter tied-for-top"];
    vector [label="vector\\nFAISS search"];
    merge [label="merge\\nIntersection or union"];
    answer [label="answer\\nOut-of-scope/clarify or results (5 or all)"];
    quality [label="quality\\nCheck answer, max 1 retry"];

    start -> analyze;
    analyze -> mongo_query;
    analyze -> vector_query;
    mongo_query -> mongo;
    vector_query -> vector;
    mongo -> merge;
    vector -> merge;
    merge -> answer;
    answer -> quality;
    quality -> answer [label="retry"];
    quality -> end [label="end"];
}
"""

WORKFLOW_STEPS = """
1. **analyze** — Reveal user intention from query + conversation history. Dismissive phrases → out_of_scope. VAGUE → needs_clarification. Else → resolved_query for search.
2. **mongo_query** / **vector_query** — Build Mongo spec (filters, sort, return_all_tied_for_top) and vector semantic query + top_k (parallel).
3. **mongo** / **vector** — Run MongoDB find (full list, filter to tied-for-top when supreme) and FAISS search (parallel).
4. **merge** — Intersection when both mongo and vector used; else union. Prefer full Mongo docs.
5. **answer** — Out-of-scope / needs_clarification → LLM reply (no template). Else: total count, show 5 or all (by user intent), “Show all” + pagination in app.
6. **quality** — Check answer; up to one retry to answer with feedback.
"""


def main():
    st.set_page_config(page_title="Product Q&A Agent", page_icon="🛒", layout="wide")

    # Session state: conversation history + example Q&A expand + streaming
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "show_more_example_qa" not in st.session_state:
        st.session_state.show_more_example_qa = False
    if "processing" not in st.session_state:
        st.session_state.processing = False
    if "stop_flag" not in st.session_state:
        st.session_state.stop_flag = [False]
    if "stream_state" not in st.session_state:
        st.session_state.stream_state = {
            "stream_status": "",
            "stream_products": [],
            "stream_answer": "",
            "processing": False,
            "pending_answer": None,
            "pending_products": None,
        }
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    # Sidebar
    with st.sidebar:
        st.title("🛒 Product Q&A")
        st.caption("Baking product catalog assistant")

        # Workflow diagram (expander label same length as Example questions expander)
        with st.expander("📐 Workflow diagram — show    ", expanded=False):
            try:
                st.graphviz_chart(WORKFLOW_DOT)
            except Exception:
                st.warning("Install graphviz to see the graph: `pip install graphviz` and (on Linux) `apt install graphviz`")
            st.caption("Agent workflow")
            st.markdown("**Steps:**")
            st.markdown(WORKFLOW_STEPS)

        # Example Q&A from tested_answer.txt (expander label same length as Workflow expander)
        with st.expander("📋 Example questions & answers", expanded=False):
            pairs = load_example_qa(TESTED_ANSWER_PATH)
            if pairs:
                show_all = st.session_state.show_more_example_qa
                to_show = pairs if show_all else pairs[:10]
                for i, (q, a) in enumerate(to_show, 1):
                    q_short = (q[:60] + "…") if len(q) > 60 else q
                    with st.expander(f"**Q{i}:** {q_short}", expanded=False):
                        st.markdown(f"**Question:** {q}")
                        st.markdown("**Answer:**")
                        st.markdown(a)
                        if st.button("Ask", key=f"ask_example_{i}"):
                            st.session_state.pending_prompt = q
                            st.rerun()
                if len(pairs) > 10:
                    if show_all:
                        if st.button("Show less", key="show_less_qa"):
                            st.session_state.show_more_example_qa = False
                            st.rerun()
                    else:
                        if st.button("Show more", key="show_more_qa"):
                            st.session_state.show_more_example_qa = True
                            st.rerun()
            else:
                st.warning("No data in tested_answer.txt. Run main.py first.")

        st.divider()
        # Download conversation (TXT and PDF)
        if st.session_state.messages:
            lines = []
            for msg in st.session_state.messages:
                role = "You" if msg["role"] == "user" else "Assistant"
                lines.append(f"{role}: {msg['content']}")
                lines.append("")
            content = "\n".join(lines)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            col_txt, col_pdf = st.columns(2)
            with col_txt:
                st.download_button(
                    "💾 Download (TXT)",
                    data=content,
                    file_name=f"conversation_{timestamp}.txt",
                    mime="text/plain",
                    key="download_conversation_txt",
                )
            with col_pdf:
                pdf_bytes = conversation_to_pdf_bytes(st.session_state.messages)
                if pdf_bytes:
                    st.download_button(
                        "📄 Download (PDF)",
                        data=pdf_bytes,
                        file_name=f"conversation_{timestamp}.pdf",
                        mime="application/pdf",
                        key="download_conversation_pdf",
                    )
                else:
                    st.caption("PDF: install fpdf2")

    # Main chat area
    st.title("Shopping Assistant")
    st.markdown("Ask about baking products: mixes, prices, recommendations, or filters for KING ARTHUR BAKING.")

    PER_PAGE = 10

    def _render_product_detail(ss, msg_idx):
        name = ss.get("view_detail_product_name")
        if not name:
            return
        doc = get_product_by_name(name)
        st.markdown("---")
        st.markdown("**Product details**")
        if st.button("Close", key="close_detail_%d" % msg_idx):
            ss.pop("view_detail_msg_idx", None)
            ss.pop("view_detail_product_name", None)
            st.rerun()
        if not doc:
            st.warning("Could not load details for this product.")
            return
        if doc.get("image"):
            st.image(doc["image"], use_container_width=True)
        st.markdown(f"**{doc.get('name', name)}**")
        if doc.get("price") is not None:
            st.markdown(f"**Price:** ${doc['price']}")
        if doc.get("rating") is not None:
            st.caption(f"Rating: {doc['rating']}" + (f" ({doc.get('review_count')} reviews)" if doc.get("review_count") else ""))
        if doc.get("description"):
            st.markdown("**Description**")
            st.markdown(doc["description"])
        if doc.get("url"):
            st.markdown(f"[View on shop →]({doc['url']})")
        for label, key in [("Category", "category"), ("Type", "type"), ("Flavor", "flavor"), ("Dietary", "dietary"), ("Tags", "tags")]:
            val = doc.get(key)
            if val and (isinstance(val, list) and val or isinstance(val, str) and val.strip()):
                if isinstance(val, list):
                    val = ", ".join(str(x) if not isinstance(x, dict) else x.get("name", str(x)) for x in val)
                st.caption(f"**{label}:** {val}")

    def _products_md(products, cap=None):
        if not products:
            return []
        lines = ["**Products found:**"]
        for p in (products[:cap] if cap else products):
            name = p.get("name") or "?"
            price = p.get("price")
            line = f"- **{name}**"
            if price is not None:
                line += f" — ${price}"
            lines.append(line)
        lines.append("---")
        return lines

    # Render history
    ss = st.session_state
    for i, msg in enumerate(ss.messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("products_full") and len(msg["products_full"]) > 5:
                expanded = ss.get("expanded_msg_%d" % i, False)
                if expanded:
                    all_products = msg["products_full"]
                    total = len(all_products)
                    num_pages = (total + PER_PAGE - 1) // PER_PAGE
                    page_key = "page_msg_%d" % i
                    current_page = ss.get(page_key, 0)
                    current_page = max(0, min(current_page, num_pages - 1)) if num_pages else 0
                    start = current_page * PER_PAGE
                    page_products = all_products[start : start + PER_PAGE]
                    st.markdown(f"**All {total} products** (page {current_page + 1} of {num_pages})")
                    for j, p in enumerate(page_products):
                        name = p.get("name") or "?"
                        price = p.get("price")
                        line = f"- **{name}**"
                        if price is not None:
                            line += f" — ${price}"
                        col_label, col_btn = st.columns([4, 1])
                        with col_label:
                            st.markdown(line)
                        with col_btn:
                            if st.button("View details", key="detail_%d_%d" % (i, start + j)):
                                ss["view_detail_msg_idx"] = i
                                ss["view_detail_product_name"] = name
                                st.rerun()
                    st.markdown("---")
                    if num_pages > 1:
                        cols = st.columns([1, 1, 2])
                        with cols[0]:
                            if st.button("Previous", key="prev_%d" % i, disabled=(current_page == 0)):
                                ss[page_key] = current_page - 1
                                st.rerun()
                        with cols[1]:
                            if st.button("Next", key="next_%d" % i, disabled=(current_page >= num_pages - 1)):
                                ss[page_key] = current_page + 1
                                st.rerun()
                    if ss.get("view_detail_msg_idx") == i and ss.get("view_detail_product_name"):
                        _render_product_detail(ss, i)
                else:
                    st.markdown(msg["content"])
                    if st.button("Show all", key="show_all_%d" % i):
                        ss["expanded_msg_%d" % i] = True
                        ss["page_msg_%d" % i] = 0
                        st.rerun()
            else:
                st.markdown(msg["content"])

    # Flush pending assistant message when stream thread just finished
    stream_state = ss.stream_state
    if stream_state.get("pending_answer") is not None and not ss.processing:
        products_list = stream_state.get("pending_products") or []
        answer_text = stream_state["pending_answer"]
        if products_list and len(products_list) > 5:
            # Drop the "feel free to ask" line since we show a "Show all" button instead.
            answer_text = re.sub(
                r"\s*If you're interested in seeing the full list[^.!?]*[.!?]\s*",
                " ",
                answer_text,
                flags=re.IGNORECASE,
            )
            answer_text = re.sub(r"\s*Feel free to ask[^.!?]*[.!?]?\s*", " ", answer_text, flags=re.IGNORECASE).strip()
            content = "\n".join(_products_md(products_list, cap=5) + [answer_text])
            ss.messages.append({
                "role": "assistant",
                "content": content,
                "products_full": products_list,
                "answer_text": answer_text,
            })
        else:
            content = "\n".join(_products_md(products_list) + [answer_text])
            ss.messages.append({"role": "assistant", "content": content})
        stream_state["pending_answer"] = None
        stream_state["pending_products"] = None
        st.rerun()

    # Start stream on new user message or pending prompt from sidebar (no blocking; thread runs in background)
    if not ss.processing:
        prompt = ss.get("pending_prompt")
        if prompt is not None:
            ss.pending_prompt = None
        else:
            prompt = st.chat_input("What do you want to know? Just let me know...")
        if prompt:
            ss.messages.append({"role": "user", "content": prompt})
            ss.processing = True
            ss.stop_flag[0] = False
            ss.stream_state = {
                "stream_status": "thinking",
                "stream_products": [],
                "stream_answer": "",
                "processing": True,
                "pending_answer": None,
                "pending_products": None,
            }
            history = ss.messages[:-1]  # previous turns only (current message is the prompt)
            thread = threading.Thread(
                target=stream_agent_thread,
                args=(prompt, ss.stream_state, ss.stop_flag),
                kwargs={"conversation_history": history},
                daemon=True,
            )
            thread.start()
            st.rerun()

    # While processing: show in-progress assistant reply and Stop button (no chat input)
    if ss.processing:
        with st.chat_message("assistant"):
            status_placeholder = st.empty()
            products_placeholder = st.empty()
            answer_placeholder = st.empty()

            def render_stream():
                s = ss.stream_state
                if s.get("stream_status") == "long_wait":
                    status_placeholder.warning("Just wait a moment. It will take a long time...")
                elif s.get("stream_status") == "thinking":
                    status_placeholder.info("Thinking…")
                elif s.get("stream_status") == "preparing":
                    status_placeholder.info("Preparing answer...")
                else:
                    status_placeholder.empty()
                if s.get("stream_products"):
                    products_placeholder.markdown("**Products found:**")
                    for p in s["stream_products"]:
                        name = p.get("name") or "?"
                        price = p.get("price")
                        line = f"- **{name}**"
                        if price is not None:
                            line += f" — ${price}"
                        products_placeholder.markdown(line)
                    products_placeholder.markdown("---")
                if s.get("stream_answer"):
                    answer_placeholder.markdown(s["stream_answer"])

            @st.fragment(run_every=timedelta(seconds=1))
            def polling():
                render_stream()
                # Sync: thread sets stream_state["processing"]=False when done
                if not ss.stream_state.get("processing") and ss.processing:
                    ss.processing = False
                    st.rerun()
                if st.button("⏹ Stop", key="stop_agent", type="primary"):
                    ss.stop_flag[0] = True
                    st.rerun()

            polling()

        # Marker at bottom so we can scroll to it
        st.markdown('<div id="chat-bottom-marker"></div>', unsafe_allow_html=True)
        # Scroll to very bottom when a new query is running (focus on current process)
        _scroll_to_bottom_js = """
        <script>
        (function() {
            function run() {
                try {
                    var doc = window.parent.document;
                    var marker = doc.getElementById('chat-bottom-marker');
                    if (marker) {
                        marker.scrollIntoView({ block: 'end', behavior: 'smooth' });
                    }
                    var app = doc.querySelector('[data-testid="stAppViewContainer"]');
                    if (app) app.scrollTop = app.scrollHeight;
                } catch (e) {}
            }
            run();
            setTimeout(run, 200);
            setTimeout(run, 600);
            setTimeout(run, 1500);
        })();
        </script>
        """
        st.components.v1.html(_scroll_to_bottom_js, height=0)


if __name__ == "__main__":
    main()
