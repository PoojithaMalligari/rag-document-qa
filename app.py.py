"""Step 3: Streamlit UI.  Run: streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="Document Q&A Assistant")
st.title("📄 Document Q&A Assistant")
st.caption("Answers come only from the uploaded documents, with sources.")

try:
    from rag import answer
except SystemExit as e:
    st.error(f"Setup problem: {e}. Add PDF files to the pdfs/ folder.")
    st.stop()

q = st.text_input("Ask a question about the documents")
if st.button("Ask") and q.strip():
    try:
        with st.spinner("Searching..."):
            reply, sources, _ = answer(q)
        st.markdown(reply)
        st.subheader("Sources")
        for name, page in sources:
            st.write(f"- {name} (page {page})")
    except Exception as e:
        st.error(f"Something went wrong: {e}")
