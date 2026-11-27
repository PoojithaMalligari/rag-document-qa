# Document Q&A Assistant (RAG)

Ask questions over a set of PDFs and get answers **with source file + page**.

**Stack:** Python, ChromaDB, sentence-transformers, Groq/Gemini LLM API, Streamlit

## How it works
PDFs → text → chunks → embeddings (MiniLM) → ChromaDB → top-k retrieval → LLM answers only from retrieved context.

## Setup
```
python -m venv venv && venv\Scripts\activate     # Windows
pip install -r requirements.txt
copy .env.example .env                           # add your API key
# put PDFs in pdfs/
python ingest.py
streamlit run app.py
```

## Evaluation
`test_questions.json` holds my hand-written questions. Run `python evaluate.py`.

| chunk size | top-k | retrieval acc. | answer acc. |
|---|---|---|---|
| 800 | 5 | _/_ | _/_ |
| 500 | 5 | _/_ | _/_ |
| 800 | 3 | _/_ | _/_ |

_(fill with MY real results)_

## Documents used
_(list the PDFs)_

## Limitations / next steps
- Add BM25 hybrid search and a reranker
- Better answer-correctness check than keyword matching

## Deploy (Streamlit Community Cloud, free)
1. Make sure `pdfs/` has your PDF files and they are pushed to GitHub (only upload PDFs you are allowed to share).
2. Go to share.streamlit.io, sign in with GitHub, click **Create app**.
3. Pick this repo, branch `main`, main file `app.py`.
4. Open **Advanced settings -> Secrets** and paste:
```
LLM_PROVIDER = "groq"
GROQ_API_KEY = "your-key-here"
```
5. Click **Deploy**. The first start builds the index automatically (takes a few minutes).

Live demo: _(add your link here)_
