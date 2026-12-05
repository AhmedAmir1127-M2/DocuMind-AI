# Required local benchmark assets

The current engine loads these files at startup. They are excluded from Git to avoid distributing research material without review. Restore them from the original local project, preserving names and paths:

- `data/processed/document_chunks_v3.jsonl`
- `models/embeddings/document_embeddings_v3.npy`
- `models/indexes/retrieval_config_v3.json`
- `models/indexes/bm25_tokenized_corpus_v3.json`
- `models/indexes/faiss_index_v3.index`
- `data/raw/` (the original eight PDFs, used for sample library and PDF viewing)

The chunk records, vectors, tokenized corpus, index and configuration must be aligned to the same V3 preprocessing run. Do not mix versions. Keep `.env`, `runtime/`, virtual environments, node modules and upgrade backups out of Git. Never copy someone else's private uploads or chat database into a distribution.

For the project owner, these assets already exist in the installed local application. For other readers, no public asset bundle or fully automated rebuilding procedure is currently provided. The original Colab notebooks should be reviewed and published before claiming reproducibility. Check each paper's license and terms before distributing either papers or derived text.
