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
