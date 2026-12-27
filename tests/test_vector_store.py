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


def test_read_time_normalization_in_search_and_all_chunks(tmp_path):
    store = ChromaVectorStore(
        persist_directory=str(tmp_path),
        collection_name="normalization_test",
    )
    raw_text = (
        "During the \u03d0inal ploughing in the \u03d0ield, control white\u03d0ly "
        "and note \ufb00 \ufb01 \ufb02 \ufb03 \ufb04 ligatures plus \u03b2-carotene."
    )
    expected_text = (
        "During the final ploughing in the field, control whitefly "
        "and note ff fi fl ffi ffl ligatures plus \u03b2-carotene."
    )
    store.add_chunks(
        chunk_ids=["soy-norm-1"],
        texts=[raw_text],
        embeddings=[[1.0, 0.0]],
        metadatas=[{
            "source": "soybean_management_advisory.pdf",
            "title": "Soybean Advisory",
            "crop": "soybean",
            "page": 6,
            "year": 2025,
            "topic": "management",
        }],
    )

    all_docs = store.all_chunks()
    assert len(all_docs) == 1
    assert all_docs[0].chunk_id == "soy-norm-1"
    assert all_docs[0].page == 6
    assert all_docs[0].source == "soybean_management_advisory.pdf"
    assert all_docs[0].text == expected_text
    assert "\u03d0" not in all_docs[0].text
    assert "\u03b2-carotene" in all_docs[0].text

    search_docs = store.search(query_embedding=[1.0, 0.0], crop="soybean", top_k=1)
    assert len(search_docs) == 1
    assert search_docs[0].chunk_id == "soy-norm-1"
    assert search_docs[0].page == 6
    assert search_docs[0].score == 1.0
    assert search_docs[0].text == expected_text
    assert "\u03d0" not in search_docs[0].text
    assert "\u03b2-carotene" in search_docs[0].text
