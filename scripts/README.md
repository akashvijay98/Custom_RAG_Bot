# Operational scripts

Run from the repository root using module syntax:

```sh
.venv/bin/python -m scripts.ingest_catalog /path/to/catalog.pdf --metadata metadata.json
```

`legacy/` retains the older PDF embedding scripts, which use older dependencies
and move processed PDFs from `data/source_pdfs/` to `data/processed_pdfs/`.
They are not part of the current catalog ingestion workflow.

`maintenance/drop_qdrant_collection.py` is the existing destructive collection
cleanup utility. Inspect its target collection before running it manually.
