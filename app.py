"""Step 3: Streamlit UI.  Run: streamlit run app.py"""
import streamlit as st
from rag import answer

st.set_page_config(page_title="Document Q&A Assistant")
st.title("📄 Document Q&A Assistant")
st.caption("Answers come only from the uploaded documents, with sources.")

q = st.text_input("Ask a question about the documents")
if st.button("Ask") and q.strip():
    with st.spinner("Searching..."):
        reply, sources, _ = answer(q)
    st.markdown(reply)
    st.subheader("Sources")
    for name, page in sources:
        st.write(f"- {name} (page {page})")
