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


def test_rice_p38_ridge_gourd_chunk_is_excluded_from_rice():
    ridge_gourd_text = (
        "Powdery Mildew in cucurbits use Hexaconazole 5% EC @1 ml/L as Foliar spray at "
        "disease onset. To control leaf spot in ridge gourd, spray 3.5 ml Indofil M-45 in 1 L water."
    )
    assert is_chunk_relevant_to_crop(ridge_gourd_text, "rice") is False
    chunks = chunk_page_text(
        text=ridge_gourd_text,
        page_number=38,
        base_metadata={"crop": "rice", "source": "rice_production_and_protection.pdf"},
        filter_crop=True,
    )
    assert chunks == []


def test_cotton_p11_mixed_sections_isolate_sesame_and_preserve_cotton():
    mixed_page = (
        "Sesame\n"
        "For effective cultivation, recommended varieties include Gujarat Til 1 and Gujarat Til 2. "
        "To manage diseases like Alternaria leaf spot or Phyllody, infected plants should be removed "
        "and, if necessary, Mancozeb 0.2% should be applied.\n\n"
        "Cotton\n"
        "For Bt cotton cultivation, select recommended hybrids suited to the region and monitor "
        "bolls carefully during flowering and boll development."
    )
    chunks = chunk_page_text(
        text=mixed_page,
        page_number=11,
        base_metadata={"crop": "cotton", "source": "cotton_production_and_protection.pdf"},
        filter_crop=True,
    )
    assert len(chunks) >= 1
    assert all("Alternaria leaf spot" not in c["text"] for c in chunks)
    assert any("Bt cotton cultivation" in c["text"] for c in chunks)
    cotton_chunk = next(c for c in chunks if "Bt cotton cultivation" in c["text"])
    assert cotton_chunk["metadata"]["section_crop"] == "cotton"
    assert cotton_chunk["metadata"]["crop_attribution_status"] == "verified"


def test_maize_p27_mixed_paddy_section_marks_unverified_and_preserves_maize():
    from app.rag.metadata import resolve_section_crop_attribution

    paddy_text = (
        "Paddy crops can be rainfed, especially for varieties like MO-4 and Tunga, "
        "while others require irrigation during critical stages such as tillering and panicle initiation."
    )
    attr = resolve_section_crop_attribution(paddy_text, "maize")
    assert attr["crop_attribution_status"] == "other_crop"
    assert is_chunk_relevant_to_crop(paddy_text, "maize") is False

    ambiguous_text = (
        "Brown leaf spot is managed by spraying Carbendazim at 1 g per litre."
    )
    amb_attr = resolve_section_crop_attribution(ambiguous_text, "maize")
    assert amb_attr["crop_attribution_status"] == "ambiguous"

    maize_text = (
        "Maize\n"
        "Maize is cultivated during both Kharif and Rabi seasons using hybrids such as CP-818 "
        "with a seed rate between 15 to 25 kg per hectare."
    )
    chunks = chunk_page_text(
        text=maize_text,
        page_number=27,
        base_metadata={"crop": "maize", "source": "maize_production_and_protection.pdf"},
        filter_crop=True,
    )
    assert len(chunks) == 1
    assert chunks[0]["metadata"]["crop_attribution_status"] == "verified"
    assert chunks[0]["metadata"]["section_crop"] == "maize"


def test_resolve_section_crop_attribution_preserves_valid_crops():
    from app.rag.metadata import resolve_section_crop_attribution

    samples = [
        ("rice", "Maintain 2-5 cm standing water in paddy during tillering."),
        ("cotton", "Pink bollworm pheromone traps are recommended in cotton."),
        ("maize", "Apply nitrogen top-dressing to maize at knee-high stage."),
        ("groundnut", "Apply gypsum to groundnut during pegging and pod formation."),
        ("soybean", "Monitor soybean for yellow mosaic virus and defoliators."),
    ]
    for crop, text in samples:
        attr = resolve_section_crop_attribution(text, crop)
        assert attr["crop"] == crop
        assert attr["crop_attribution_status"] == "verified"
