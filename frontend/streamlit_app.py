import streamlit as st
import requests

CHAT_API = "http://127.0.0.1:8000/chat"
INGEST_API = "http://127.0.0.1:8000/ingest"

st.title("RAG Demo System")

# -------------------------
# SESSION STATE
# -------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -------------------------
# TABS
# -------------------------
tab1, tab2 = st.tabs(["Chat", "Ingest"])

# =========================
# CHAT TAB
# =========================
with tab1:
    st.header("Chat with your data")

    query = st.text_input("Ask something")

    if st.button("Send") and query.strip():
        response = requests.post(CHAT_API, json={"query": query})
        data = response.json()

        st.session_state.chat_history.append(data)

    # render history
    for item in st.session_state.chat_history:
        st.subheader("Answer")
        st.write(item["answer"])

        st.subheader("Retrieved chunks")

        chunks = item.get("retrieved_chunks", [])
        for chunk in chunks:
            # chunk is likely dict (text + score)
            st.write(f"**{chunk['score']:.3f}** → {chunk['text']}")

# =========================
# INGEST TAB
# =========================
with tab2:
    st.header("Ingest new documents")

    text = st.text_area("Paste text here")

    if st.button("Ingest") and text.strip():
        response = requests.post(
            INGEST_API,
            json={"text": text}
        )

        data = response.json()

        st.success(data["status"])
        st.write(f"Chunks in DB: {data['chunks_in_db']}")