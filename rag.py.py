"""Step 2: retrieve relevant chunks and ask the LLM.
If the vector index does not exist yet (e.g. first run on Streamlit Cloud),
it is built automatically from the PDFs in pdfs/."""
import chromadb
from sentence_transformers import SentenceTransformer
import config
from llm import call_llm

_model = SentenceTransformer(config.EMBED_MODEL)


def _get_collection():
    try:
        col = chromadb.PersistentClient(path=config.DB_PATH).get_collection(config.COLLECTION)
        if col.count() > 0:
            return col
    except Exception:
        pass
    import ingest
    ingest.main()   # builds the index from pdfs/
    return chromadb.PersistentClient(path=config.DB_PATH).get_collection(config.COLLECTION)


_col = _get_collection()


def retrieve(question, k=config.TOP_K):
    r = _col.query(query_embeddings=[_model.encode(question).tolist()], n_results=k)
    return r["documents"][0], r["metadatas"][0]


def answer(question, k=config.TOP_K):
    docs, metas = retrieve(question, k)
    context = "\n\n".join(f"[{m['source']} p.{m['page']}] {d}" for d, m in zip(docs, metas))
    prompt = (
        "Answer ONLY using the context below. If the answer is not in the context, "
        "say 'I could not find this in the documents.' Mention the source file and page.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    sources = sorted({(m["source"], m["page"]) for m in metas})
    return call_llm(prompt), sources, metas
