# Dependencies

Install `app.txt` for the full application, or `ingestion.txt` for the standalone
catalog API. `runtime.lock` preserves the existing local RAG environment snapshot.
The ingestion dependencies retain their existing version ranges.

`legacy/` preserves the original dependency snapshots byte-for-byte, including
their original encodings. They describe older environments and are not the
installation entry point for the current app. This reorganization does not
upgrade or resolve dependency versions.
