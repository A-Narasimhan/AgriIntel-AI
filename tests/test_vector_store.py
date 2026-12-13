from app.rag.vector_store import ChromaVectorStore


def test_source_sync_removes_stale_ids_and_keeps_other_records(tmp_path):
    store = ChromaVectorStore(
        persist_directory=str(tmp_path),
        collection_name="source_sync_test",
    )
    metadata = {"source": "groundnut.pdf", "crop": "groundnut"}
    store.sync_source_chunks(
        source="groundnut.pdf",
        crop="groundnut",
        chunk_ids=["current", "stale"],
        texts=["current source text", "old source text"],
        embeddings=[[0.1, 0.2], [0.2, 0.3]],
        metadatas=[metadata, metadata],
    )
    store.add_chunks(
        chunk_ids=["unrelated"],
        texts=["cotton source text"],
        embeddings=[[0.3, 0.4]],
        metadatas=[{"source": "cotton.pdf", "crop": "cotton"}],
    )

    synced = store.sync_source_chunks(
        source="groundnut.pdf",
        crop="groundnut",
        chunk_ids=["current", "new", "new"],
        texts=["updated source text", "new source text", "duplicate source text"],
        embeddings=[[0.4, 0.5], [0.5, 0.6], [0.6, 0.7]],
        metadatas=[metadata, metadata, metadata],
    )

    assert synced == 2
    assert store.count() == 3
    groundnut = store._collection.get(
        where={"$and": [{"source": "groundnut.pdf"}, {"crop": "groundnut"}]},
        include=["documents", "metadatas"],
    )
    assert set(groundnut["ids"]) == {"current", "new"}
    assert groundnut["documents"][groundnut["ids"].index("current")] == "updated source text"
    assert store._collection.get(ids=["unrelated"])["ids"] == ["unrelated"]


def test_counts_by_crop_uses_vector_metadata(tmp_path):
    store = ChromaVectorStore(
        persist_directory=str(tmp_path),
        collection_name="crop_counts_test",
    )
    store.add_chunks(
        chunk_ids=["rice-1", "rice-2", "cotton-1", "unknown-1"],
        texts=["rice one", "rice two", "cotton one", "unclassified"],
        embeddings=[[0.1, 0.2], [0.2, 0.3], [0.3, 0.4], [0.4, 0.5]],
        metadatas=[
            {"crop": "rice"},
            {"crop": "rice"},
            {"crop": "cotton"},
            {"crop": "unknown"},
        ],
    )

    assert store.counts_by_crop(["rice", "cotton", "maize"]) == {
        "rice": 2,
        "cotton": 1,
        "maize": 0,
    }
