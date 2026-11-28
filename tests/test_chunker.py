"""
Unit tests for text chunker and page boundary preservation.
"""

from app.rag.chunker import (
    chunk_page_text,
    clean_text,
    is_chunk_relevant_to_crop,
    repair_chunk_start,
)


def test_clean_text_removes_excessive_whitespace():
    raw = "Line 1   with spaces.\r\n\r\n\r\n\r\nLine 2.\n\nLine 3."
    cleaned = clean_text(raw)
    assert "\r" not in cleaned
    assert "Line 1 with spaces." in cleaned
    assert "\n\n\n" not in cleaned


def test_chunk_page_text_preserves_page_number():
    text = (
        "Agricultural guideline paragraph 1. " * 30 +
        "\n\nAgricultural guideline paragraph 2. " * 30
    )
    base_meta = {"crop": "rice", "source": "test.pdf"}
    chunks = chunk_page_text(
        text=text,
        page_number=5,
        base_metadata=base_meta,
        chunk_size=500,
        chunk_overlap=50,
    )

    assert len(chunks) >= 2
    for c in chunks:
        assert c["metadata"]["page"] == 5
        assert c["metadata"]["crop"] == "rice"
        assert len(c["text"]) <= 600


def test_default_chunking_separates_recommendations_on_dense_pages():
    relevant_sentence = (
        "Timely irrigation is crucial during flowering, pegging, and pod development in dry spells."
    )
    text = " ".join(
        ["Groundnut seed rates and spacing depend on the regional variety."] * 10
        + [relevant_sentence]
        + ["Groundnut fertilizer recommendations depend on soil tests."] * 8
    )

    chunks = chunk_page_text(
        text=text,
        page_number=9,
        base_metadata={"crop": "groundnut", "source": "guide.pdf"},
    )

    assert len(chunks) > 1
    assert any(relevant_sentence in chunk["text"] for chunk in chunks)
    assert all(chunk["metadata"]["page"] == 9 for chunk in chunks)


def test_chunk_overlap_does_not_start_mid_sentence():
    text = (
        "Rice blast causes lesions on leaves and panicles. "
        "Field sanitation reduces disease pressure. "
        "Use recommended management practices for affected fields. "
    ) * 20
    chunks = chunk_page_text(
        text=text,
        page_number=5,
        base_metadata={"crop": "rice"},
        chunk_size=180,
        chunk_overlap=50,
    )

    assert len(chunks) >= 2
    for chunk in chunks[1:]:
        assert chunk["text"][0].isupper()


def test_long_sentence_is_not_split_into_mid_sentence_fragment():
    text = "Maize Fall Armyworm control " + ("requires careful monitoring " * 80) + "."
    chunks = chunk_page_text(
        text=text,
        page_number=4,
        base_metadata={"crop": "maize"},
        chunk_size=180,
        chunk_overlap=50,
    )

    assert len(chunks) == 1
    assert chunks[0]["text"].startswith("Maize")


def test_repair_chunk_start_removes_legacy_overlap_fragment():
    assert repair_chunk_start("well as the spores remain in soil. Therefore, plough deeply.") == (
        "Therefore, plough deeply."
    )
    assert repair_chunk_start("Maize fertilizer guidance starts here.") == (
        "Maize fertilizer guidance starts here."
    )


def test_chunk_page_text_filters_short_noise():
    short_noise = "Pg 1"
    chunks = chunk_page_text(
        text=short_noise,
        page_number=1,
        base_metadata={"crop": "cotton"},
        min_chunk_length=40,
    )
    assert len(chunks) == 0


def test_chunk_page_text_filters_cross_crop_contamination():
    # A chunk mentioning Maize Fall Armyworm should be rejected if the target crop is groundnut
    faw_maize_text = (
        "Fall army worm in maize: Summer ploughing, collection & destruction of egg masses, "
        "installation of pheromone traps (S. frugiperda) @ 4/acre. Sowing of maize border crop."
    )
    rejected_chunks = chunk_page_text(
        text=faw_maize_text,
        page_number=2,
        base_metadata={"crop": "groundnut", "source": "groundnut_guide.pdf"},
        filter_crop=True,
    )
    assert len(rejected_chunks) == 0

    # A chunk mentioning groundnut should be retained
    groundnut_text = (
        "Groundnut cultivation practices: Farmers are advised to take up summer ploughing and select "
        "high yielding groundnut varieties like TCGS 1694. Suitable time for sowing is July."
    )
    accepted_chunks = chunk_page_text(
        text=groundnut_text,
        page_number=2,
        base_metadata={"crop": "groundnut", "source": "groundnut_guide.pdf"},
        filter_crop=True,
    )
    assert len(accepted_chunks) == 1
    assert accepted_chunks[0]["metadata"]["crop"] == "groundnut"


def test_is_chunk_relevant_to_crop():
    # Valid crop mention
    assert is_chunk_relevant_to_crop("Apply fertilizer to cotton field.", "cotton") is True
    # General guideline without any other crop mention
    assert is_chunk_relevant_to_crop("Deep ploughing and field sanitation are recommended.", "groundnut") is True
    # Contaminated: mentions maize and not groundnut
    assert is_chunk_relevant_to_crop("Control fall armyworm in maize crops.", "groundnut") is False
    # Cross-mention: mentions both groundnut and redgram/maize border
    assert is_chunk_relevant_to_crop("Intercropping groundnut with redgram or maize border crop.", "groundnut") is True
