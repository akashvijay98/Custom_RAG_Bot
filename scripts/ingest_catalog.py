"""Ingest a catalog locally using the same service as POST /catalog/documents."""
import argparse
import json
from pathlib import Path



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--metadata", type=Path, help="JSON vehicle/page mappings; omit to stage unassigned facts")
    args = parser.parse_args()
    from rag_bot.app import app
    from rag_bot.catalog.api import service
    metadata = json.loads(args.metadata.read_text()) if args.metadata else {}
    with app.app_context():
        result = service().ingest(args.pdf.read_bytes(), args.pdf.name, metadata)
        print(json.dumps({k: v for k, v in result.items() if k != "facts"}, indent=2))
        print(f"{len(result['facts'])} specification candidates staged for review")


if __name__ == "__main__":
    main()
