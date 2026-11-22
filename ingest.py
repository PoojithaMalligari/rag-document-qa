"""Step 1: read PDFs -> chunk -> embed -> store in ChromaDB.  Run: python ingest.py"""
import glob
import os
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import config


def chunk_text(text, size, overlap):
    text = " ".join(text.split())
    step = max(size - overlap, 1)
    return [text[i:i + size] for i in range(0, len(text), step) if text[i:i + size].strip()]


def main():
    pdfs = glob.glob("pdfs/*.pdf")
    if not pdfs:
        raise SystemExit("No PDFs found in pdfs/ - add some first.")

    model = SentenceTransformer(config.EMBED_MODEL)
    client = chromadb.PersistentClient(path=config.DB_PATH)
    try:
        client.delete_collection(config.COLLECTION)   # rebuild fresh each run
    except Exception:
        pass
    col = client.create_collection(config.COLLECTION)

    ids, docs, metas = [], [], []
    for pdf in pdfs:
        name = os.path.basename(pdf)
        for page_no, page in enumerate(PdfReader(pdf).pages, start=1):
            for c in chunk_text(page.extract_text() or "", config.CHUNK_SIZE, config.CHUNK_OVERLAP):
                ids.append(str(len(ids)))
                docs.append(c)
                metas.append({"source": name, "page": page_no})

    print(f"{len(pdfs)} PDFs -> {len(docs)} chunks. Embedding...")
    for i in range(0, len(docs), 64):   # batch for speed
        batch = docs[i:i + 64]
        col.add(ids=ids[i:i + 64], documents=batch,
                embeddings=model.encode(batch).tolist(), metadatas=metas[i:i + 64])
    print("Done. Index saved in", config.DB_PATH)


if __name__ == "__main__":
    main()
