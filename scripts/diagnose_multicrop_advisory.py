import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.query_service import query_service
from app.services.retrieval_service import retrieval_service
from app.services.llm_service import llm_service
from app.services.weather_service import weather_service


QUERIES = [
    ("RICE-01", "rice", "How can blast disease be managed in rice?", "Warangal", "vegetative"),
    ("COTTON-08", "cotton", "How should whitefly be monitored and managed in cotton?", "Guntur", "vegetative"),
    ("MAIZE-01", "maize", "How can fall armyworm damage be identified and managed in maize?", "Hyderabad", "vegetative"),
    ("GROUNDNUT-01", "groundnut", "What causes Tikka leaf spot in groundnut and how is it controlled?", "Guntur", "vegetative"),
    ("SOYBEAN-04", "soybean", "How should semiloopers and defoliating caterpillars be managed in soybean?", "Indore", "vegetative"),
]


def chunk_summary(chunk):
    return {
        "chunk_id": chunk.chunk_id,
        "source": chunk.source,
        "title": chunk.title,
        "page": chunk.page,
        "crop": chunk.crop,
        "regional_scope": chunk.regional_scope,
        "score": chunk.score,
        "fusion_score": chunk.fusion_score,
        "rerank_score": chunk.rerank_score,
        "text": chunk.text,
    }


async def main():
    report = []
    for query_id, crop, query, location, stage in QUERIES:
        detected_crop, intent, detected_stage = query_service.extract_context(
            query=query,
            explicit_crop=crop,
            explicit_stage=stage,
        )
        intents = query_service.extract_intents(query)
        vector = retrieval_service.embedding.embed_query(query)
        candidate_k = 20
        semantic = retrieval_service.vector_store.search(
            query_embedding=vector,
            crop=crop,
            top_k=candidate_k,
        )
        lexical = retrieval_service._lexical_search(query, crop, candidate_k)
        fused = retrieval_service._fuse_candidates(semantic, lexical, candidate_k)
        chunks = retrieval_service.retrieve(
            query=query,
            crop=crop,
            top_k=4,
            intent=intent,
            intents=intents,
            location=location,
            growth_stage=stage,
        )
        weather = await weather_service.get_weather(location)
        advisory, sources, grounded = await llm_service.generate_advisory(
            query=query,
            crop=crop,
            location=location,
            weather=weather,
            chunks=chunks,
            crop_stage=stage,
            intent=intent,
            intents=intents,
        )
        supported, unsupported = llm_service.intent_coverage(
            query=query,
            crop=crop,
            location=location,
            chunks=chunks,
            crop_stage=stage,
            intents=intents,
        )
        report.append({
            "query_id": query_id,
            "query": query,
            "location": location,
            "detected": {
                "crop": detected_crop,
                "intent": intent,
                "intents": intents,
                "stage": detected_stage,
            },
            "semantic": [chunk_summary(c) for c in semantic[:10]],
            "lexical": [chunk_summary(c) for c in lexical[:10]],
            "rrf": [chunk_summary(c) for c in fused[:10]],
            "filtered_chunks": [chunk_summary(c) for c in chunks],
            "coverage": {
                "supported": supported,
                "unsupported": unsupported,
                "grounded": grounded,
            },
            "advisory": advisory,
            "sources": [
                {
                    "source": s.source_id,
                    "title": s.title,
                    "institution": s.institution,
                    "page": s.page,
                    "url": s.source_url,
                }
                for s in sources
            ],
        })

    output_path = ROOT / "diagnostics" / "multicrop_diagnostic.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)


asyncio.run(main())
