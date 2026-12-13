"""
Agricultural PDF document ingestion service using PyMuPDF.

Preserves page numbers and provenance metadata during text extraction,
chunking, embedding, and vector database indexing.
"""

from pathlib import Path
from typing import Dict, Any, List, Optional
import json
import pymupdf as fitz

from app.core.config import settings
from app.rag.chunker import chunk_page_text
from app.rag.metadata import create_chunk_id, validate_chunk_metadata, normalize_crop_name
from app.rag.vector_store import vector_store
from app.services.embedding_service import embedding_service


def normalize_pdf_text(text: str) -> str:
    """Expand PDF glyph variants for common ligatures and beta symbol encoding."""
    replacements = {
        "\u03d0": "f",
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
    }
    return text.translate(str.maketrans(replacements))


class IngestionService:
    """Handles parsing agricultural PDFs, generating embeddings, and storing in ChromaDB."""

    def __init__(self, sources_path: Optional[Path] = None, kb_dir: Optional[Path] = None):
        self.sources_path = sources_path or settings.sources_registry_path
        self.kb_dir = kb_dir or settings.knowledge_base_dir
        self.registry = self._load_sources_registry()

    def _load_sources_registry(self) -> Dict[str, Any]:
        """Load sources.json registry if it exists."""
        if self.sources_path.exists():
            try:
                with open(self.sources_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"Warning: Failed to load sources registry: {e}")
        return {"sources": []}

    def _get_source_metadata(self, crop: str, filename: str) -> Dict[str, Any]:
        """Find matching source metadata from sources.json, or build sensible defaults."""
        sources = self.registry.get("sources", [])
        for src in sources:
            if src.get("crop") == crop and src.get("filename") == filename:
                return src

        # Fallback metadata if not explicitly registered in sources.json
        return {
            "source_id": f"{crop}-{Path(filename).stem}",
            "crop": crop,
            "title": f"ICAR Package of Practices for {crop.capitalize()}",
            "institution": "ICAR Research Institute",
            "year": 2024,
            "document_type": "technical_bulletin",
            "topic": "cultivation, disease_and_pest_management",
            "filename": filename,
        }

    def ingest_pdf(self, pdf_path: Path, crop: str) -> Dict[str, Any]:
        """
        Extract text from a single agricultural PDF page-by-page, chunk it with provenance,
        embed, and index into ChromaDB.

        If the source registry marks this document as ``requires_ocr: true``, indexing is
        skipped and a warning is printed. Registry entries may limit indexing to selected
        original pages and a bounded section; page citations retain the original numbers.
        The PDF file is never modified or deleted.
        """
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        normalized_crop = normalize_crop_name(crop) or "general"
        source_meta = self._get_source_metadata(normalized_crop, pdf_path.name)

        # Fix 2: Skip scanned-image PDFs that require OCR before text can be extracted.
        # Silently extracting zero chunks from a raster PDF would pollute retrieval metrics
        # with a false zero-hit result. Instead we surface the problem explicitly.
        if source_meta.get("requires_ocr"):
            print(
                f"[SKIP] {pdf_path.name} ({normalized_crop}): requires OCR before indexing. "
                f"ocr_status={source_meta.get('ocr_status', 'unknown')}. "
                "Place a text-layer PDF or run OCR and re-ingest."
            )
            return {
                "file": pdf_path.name,
                "crop": normalized_crop,
                "pages": 0,
                "chunks_indexed": 0,
                "status": "skipped_requires_ocr",
            }

        included_pages = source_meta.get("include_pages")
        if included_pages is not None and (
            not isinstance(included_pages, list)
            or not all(isinstance(page, int) and page > 0 for page in included_pages)
        ):
            raise ValueError(
                f"Invalid include_pages for {pdf_path.name}; expected positive page numbers."
            )

        section_start = source_meta.get("section_start")
        section_end = source_meta.get("section_end")
        if section_start is not None or section_end is not None:
            if (
                not isinstance(section_start, str)
                or not section_start
                or not isinstance(section_end, str)
                or not section_end
            ):
                raise ValueError(
                    f"Both section_start and section_end are required for {pdf_path.name}."
                )

        doc = fitz.open(str(pdf_path))
        total_pages = len(doc)
        all_chunks: List[Dict[str, Any]] = []

        try:
            for page_idx in range(total_pages):
                page_num = page_idx + 1  # 1-indexed page number
                if included_pages is not None and page_num not in included_pages:
                    continue

                page_text = normalize_pdf_text(doc[page_idx].get_text())
                if section_start is not None and section_end is not None:
                    folded_text = page_text.casefold()
                    start_idx = folded_text.find(section_start.casefold())
                    if start_idx < 0:
                        raise ValueError(
                            f"Section start marker not found on page {page_num} "
                            f"of {pdf_path.name}: {section_start}"
                        )
                    end_idx = folded_text.find(
                        section_end.casefold(), start_idx + len(section_start)
                    )
                    if end_idx < 0:
                        raise ValueError(
                            f"Section end marker not found on page {page_num} "
                            f"of {pdf_path.name}: {section_end}"
                        )
                    page_text = page_text[start_idx:end_idx]

                base_meta = {
                    "crop": normalized_crop,
                    "source": pdf_path.name,
                    "title": source_meta.get("title", f"{normalized_crop.capitalize()} Advisory"),
                    "institution": source_meta.get("institution", "ICAR"),
                    "year": source_meta.get("year", 2024),
                    "topic": source_meta.get("topic", "crop_management"),
                }

                # Keep crop filtering enabled after any registered page/section selection.
                page_chunks = chunk_page_text(
                    text=page_text,
                    page_number=page_num,
                    base_metadata=base_meta,
                    chunk_size=settings.chunk_size,
                    chunk_overlap=settings.chunk_overlap,
                    filter_crop=True,
                )
                all_chunks.extend(page_chunks)
        finally:
            doc.close()

        if not all_chunks:
            return {
                "file": pdf_path.name,
                "crop": normalized_crop,
                "pages": total_pages,
                "chunks_indexed": 0,
                "status": "empty_or_no_text",
            }

        # Prepare for vector indexing
        chunk_ids: List[str] = []
        texts: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        for chk in all_chunks:
            meta = validate_chunk_metadata(chk["metadata"])
            cid = create_chunk_id(meta["source"], meta["page"], meta["chunk_index"], chk["text"])
            chunk_ids.append(cid)
            texts.append(chk["text"])
            metadatas.append(meta)

        # Generate embeddings in batch
        embeddings = embedding_service.embed_texts(texts)

        # Store in ChromaDB
        indexed_count = vector_store.sync_source_chunks(
            source=pdf_path.name,
            crop=normalized_crop,
            chunk_ids=chunk_ids,
            texts=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        return {
            "file": pdf_path.name,
            "crop": normalized_crop,
            "pages": total_pages,
            "chunks_indexed": indexed_count,
            "status": "success",
        }

    def ingest_all_crops(self) -> Dict[str, Any]:
        """
        Scan all crop folders in data/knowledge_base/ and ingest all PDF documents.
        """
        results = {}
        total_chunks = 0
        total_files = 0

        for crop in settings.supported_crops:
            crop_dir = self.kb_dir / crop
            if not crop_dir.exists():
                continue

            pdf_files = list(crop_dir.glob("*.pdf"))
            crop_results = []

            for pdf in pdf_files:
                res = self.ingest_pdf(pdf, crop)
                crop_results.append(res)
                total_chunks += res.get("chunks_indexed", 0)
                total_files += 1

            results[crop] = {
                "files_count": len(pdf_files),
                "details": crop_results,
            }

        return {
            "total_files": total_files,
            "total_chunks_indexed": total_chunks,
            "crops": results,
            "current_vector_count": vector_store.count(),
        }


# Global instance
ingestion_service = IngestionService()
