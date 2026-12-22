"""
Unit tests for deterministic query understanding and context extraction.
"""

from app.services.query_service import query_service


def test_crop_extraction_explicit_overrides_query():
    crop, intent, stage = query_service.extract_context(
        query="Tell me about spraying in maize",
        explicit_crop="cotton"
    )
    assert crop == "cotton"


def test_crop_extraction_from_query_keywords():
    test_cases = [
        ("How to control blast disease in paddy fields?", "rice"),
        ("What is the pink bollworm spray in cotton?", "cotton"),
        ("Spacing recommended for hybrid corn", "maize"),
        ("Tikka disease in groundnut crop", "groundnut"),
        ("Yellow mosaic virus in soybean plants", "soybean"),
    ]
    for q, expected_crop in test_cases:
        crop, _, _ = query_service.extract_context(q)
        assert crop == expected_crop, f"Failed for query: {q}"


def test_query_crop_is_retained_for_conflict_detection():
    assert query_service.extract_query_crop(
        "What are blast symptoms in groundnut?"
    ) == "groundnut"


def test_intent_classification():
    test_cases = [
        ("How to manage whitefly and thrips?", "pest"),
        ("Leaf blight with brown spots on leaves", "disease"),
        ("How many times should I irrigate during drought?", "irrigation"),
        ("What is the urea and DAP requirement?", "nutrient_management"),
        ("How to control weeds in field?", "weed"),
        ("What is the seed rate and sowing spacing?", "cultivation"),
        ("When to harvest and what is expected yield?", "harvesting"),
        ("When should cotton be harvested?", "harvesting"),
        ("At what stage should soybean be picked?", "harvesting"),
    ]
    for q, expected_intent in test_cases:
        _, intent, _ = query_service.extract_context(q)
        assert intent == expected_intent, f"Failed intent for query: {q}"


def test_multi_intent_query_preserves_all_requirements():
    query = "How to control Fall Armyworm and apply fertilizers in maize crop?"

    assert query_service.extract_intents(query) == ["pest", "nutrient_management"]
    assert query_service.extract_context(query, explicit_crop="maize")[1] == "pest"


def test_irrigation_intent_recognizes_natural_inflections():
    queries = [
        "When should maize be irrigated around tasseling and silking?",
        "How often is groundnut irrigated during flowering?",
        "When should I irrigate soybean during pod formation?",
        "What irrigation schedule is recommended for cotton?",
        "How do farmers keep rice fields moist during dry spells?",
    ]

    for query in queries:
        assert "irrigation" in query_service.extract_intents(query)


def test_benchmark_retrieval_intents_recognize_awds_nutrients_and_beetles():
    cases = [
        (
            "How should I manage alternate wetting and drying in rice?",
            "irrigation",
        ),
        (
            "When should I apply nitrogen to cotton during boll formation?",
            "nutrient_management",
        ),
        (
            "What should I do about girdle beetle in soybean?",
            "pest",
        ),
        (
            "What should I do about brown planthopper in rice?",
            "pest",
        ),
        (
            "How can aphids be managed in groundnut?",
            "pest",
        ),
    ]

    for query, expected_intent in cases:
        assert expected_intent in query_service.extract_intents(query)


def test_named_pest_terms_include_plural_and_source_spelling_aliases():
    aphids = query_service.extract_pest_terms(
        "How can aphids be managed in groundnut?"
    )
    planthopper = query_service.extract_pest_terms(
        "What should I do about brown planthoppers in rice?"
    )

    assert aphids == ["aphid", "aphids"]
    assert planthopper == [
        "planthopper",
        "planthoppers",
        "brown plant hopper",
    ]


def test_multi_intent_disease_and_irrigation_is_preserved():
    query = (
        "How should Tikka disease be managed in groundnut, and when should "
        "the crop be irrigated during flowering?"
    )

    assert query_service.extract_intents(query) == ["disease", "irrigation"]


def test_yellow_mosaic_aliases_are_kept_as_one_disease():
    terms = query_service.extract_disease_terms(
        "How to manage yellow mosaic virus in Glycine max?"
    )

    assert {"yellow mosaic", "ymv", "ymd", "mymiv", "mymv"}.issubset(terms)
    assert "disease" in query_service.extract_intents(
        "How to manage MYMIV and weeds in soybean?"
    )
    assert "weed" in query_service.extract_intents(
        "How to manage MYMIV and weeds in soybean?"
    )


def test_priority_scenarios_resolve_all_requested_intents():
    cases = [
        ("rice", "How to identify rice blast and manage irrigation?", {"disease", "irrigation"}),
        ("cotton", "How to manage cotton water stress during a dry spell?", {"irrigation"}),
        ("groundnut", "How to manage Tikka disease and irrigation in groundnut?", {"disease", "irrigation"}),
        ("maize", "How to manage fall armyworm and NPK nutrients in maize?", {"pest", "nutrient_management"}),
        ("soybean", "How to manage yellow mosaic virus and weeds in soybean?", {"disease", "weed"}),
    ]

    for crop, query, expected_intents in cases:
        assert query_service.extract_query_crop(query) == crop
        assert expected_intents.issubset(set(query_service.extract_intents(query)))


def test_growth_stage_extraction():
    crop, intent, stage = query_service.extract_context(
        "Severe water stress during flowering stage in cotton",
        explicit_crop="cotton"
    )
    assert crop == "cotton"
    assert intent == "irrigation"
    assert "flowering" in stage.lower()


def test_query_aliases_and_location_are_extracted_from_farmer_wording():
    crop, intent, stage = query_service.extract_context(
        "Should I water cotten in the field near Guntur during flowering?"
    )

    assert crop == "cotton"
    assert intent == "irrigation"
    assert stage == "flowering / reproductive"
    assert query_service.extract_location(
        "Should I water cotten in the field near Guntur during flowering?"
    ) == "Guntur"


def test_location_extraction_skips_generic_field_references():
    assert query_service.extract_location(
        "How should rice be irrigated in the field during flowering?"
    ) is None


def test_query_quality_review_intent_and_location_regressions():
    cases = [
        ("What fertiliser is recommened for cotton when flowering begins?", "nutrient_management"),
        ("What signs show that groundnut pods are mature?", "harvesting"),
        ("When should maize be harvested, and what moisture or drying guidance applies afterward?", "harvesting"),
    ]
    for query, expected_intent in cases:
        assert expected_intent in query_service.extract_intents(query)

    assert query_service.extract_location(
        "Will heavy rain and high humidity in Warangal affect spraying rice for blast tomorrow?"
    ) == "Warangal"
    assert query_service.extract_location(
        "Can rain and strong winds in Hyderabad make it unsafe to spray maize this evening?"
    ) == "Hyderabad"
    assert query_service.extract_location(
        "How should maize be watered at tasseling?"
    ) is None
    assert query_service.extract_location(
        "How do I monitor pink bollworm in kapas?"
    ) is None
    assert query_service.extract_location(
        "Should nitrogen be top-dressed to makka at knee-high stage?"
    ) is None
    assert query_service.extract_location(
        "Soybean leaves show yellow mosaic; distinguish it from nutrient stress."
    ) is None
    assert query_service.extract_growth_stage(
        "Should nitrogen be top-dressed at the knee-high stage?"
    ) == "vegetative"


def test_query_understanding_handles_spelling_and_farmer_synonyms():
    cases = [
        (
            "Is irrigation recommened for cotten in a dry season?",
            "cotton",
            "irrigation",
        ),
        (
            "What crop food should I use for makka?",
            "maize",
            "nutrient_management",
        ),
        (
            "What can I do about brown spots on groundnut leaves?",
            "groundnut",
            "disease",
        ),
        (
            "How do I grow soya during the rainy season?",
            "soybean",
            "cultivation",
        ),
    ]

    for query, expected_crop, expected_intent in cases:
        assert query_service.extract_query_crop(query) == expected_crop
        assert expected_intent in query_service.extract_intents(query)

    assert query_service.extract_disease_terms(
        "brown spots on groundnut leaves"
    ) == ["brown spot"]


def test_query_expansion_preserves_original_question_and_adds_crop_vocabulary():
    query = "What crop food should I use for makka?"

    expanded = query_service.expanded_retrieval_query(
        query,
        "maize",
        ["nutrient_management"],
    )

    assert "maize" in expanded
    assert "fertilizer" in expanded
    assert "nitrogen" in expanded
    assert "crop food" in expanded
