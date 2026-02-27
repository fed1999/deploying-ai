import json
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# Input dataset produced by dataset generation script
DATA = Path(__file__).resolve().parent.parent / "data" / "service2_dataset.jsonl"

# Directory for locally persisted Chroma
DB_DIR = Path(__file__).resolve().parent.parent / "chroma_db"

# Name of the semantic search collection
COLLECTION_NAME = "service2_kb"

def main():

    # Check if directory exists
    DB_DIR.mkdir(parents=True, exist_ok=True)

    # PersistentClient stores embeddings on disk
    client = chromadb.PersistentClient(path=str(DB_DIR))

    # Embedding model used BOTH for indexing and querying
    embed_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

    # To be able to re-run the script (i.e. rebuild collection cleanly)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    
    # Create collection with embedding function attached
    col = client.create_collection(name=COLLECTION_NAME, embedding_function=embed_fn)

    # Load dataset
    ids, documents, metadatas = [], [], []
    with DATA.open("r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            ids.append(d["id"])
            documents.append(d["text"])
            tags = d.get("tags", [])
            if isinstance(tags, list):
                tags = ",".join(str(t) for t in tags)

            metadatas.append({
                "title": str(d.get("title", "")),
                "source": str(d.get("source", "")),
                "region": str(d.get("region", "")),
                "season": str(d.get("season", "")),
                "tags": tags,
            })

    BATCH_SIZE = 1000  # limiting batch size to avoid hitting max batch size limit

    total = len(ids)
    for start in range(0, total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total)
        col.add(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )
        print(f"Added {end}/{total}")

    print(f"Built collection '{COLLECTION_NAME}' with {len(ids)} docs at {DB_DIR}")

if __name__ == "__main__":
    main()