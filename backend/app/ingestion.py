"""
LangChain Document Loaders, Text Cleaning, and RecursiveCharacterTextSplitter Pipeline.
=======================================================================================
Supports all 4 hospital dataset formats (PDF, DOCX, Markdown, CSV) using LangChain
BaseLoader subclasses, preserves rich policy metadata, computes deterministic SHA-256
file hashes for incremental indexing, and generates traceable chunk IDs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Iterator

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from backend.app.config import PROJECT_ROOT, settings


# =============================================================================
# TEXT CLEANING
# =============================================================================

def clean_text(raw_text: str) -> str:
    """Clean extracted document text while preserving section structure."""
    if not raw_text:
        return ""
    text = unicodedata.normalize("NFKC", raw_text)
    # Remove null bytes and non-printable control chars (keep newline & tab)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Repair hyphenated line breaks common in PDF extraction
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Normalize Windows/Mac newlines
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse excessive spaces/tabs within lines
    text = re.sub(r"[ \t]+", " ", text)
    # Strip trailing whitespace on each line
    text = "\n".join(line.strip() for line in text.split("\n"))
    # Collapse 3+ consecutive newlines into double newline
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file for change detection."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


# =============================================================================
# LANGCHAIN DOCUMENT LOADERS (4 FORMATS)
# =============================================================================

class HospitalPDFLoader(BaseLoader):
    """LangChain BaseLoader for PDF policy documents via pypdf."""

    def __init__(self, file_path: Path, base_metadata: dict[str, Any]) -> None:
        self.file_path = file_path
        self.base_metadata = base_metadata

    def lazy_load(self) -> Iterator[Document]:
        reader = PdfReader(str(self.file_path))
        pages_text = []
        for idx, page in enumerate(reader.pages):
            extracted = page.extract_text() or ""
            cleaned = clean_text(extracted)
            if cleaned:
                pages_text.append(cleaned)
        full_text = "\n\n".join(pages_text)
        meta = dict(self.base_metadata)
        meta["page_count"] = len(reader.pages)
        yield Document(page_content=full_text, metadata=meta)


class HospitalDocxLoader(BaseLoader):
    """LangChain BaseLoader for DOCX files using stdlib OpenXML parsing."""

    def __init__(self, file_path: Path, base_metadata: dict[str, Any]) -> None:
        self.file_path = file_path
        self.base_metadata = base_metadata

    def lazy_load(self) -> Iterator[Document]:
        paragraphs: list[str] = []
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        with zipfile.ZipFile(self.file_path, "r") as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        for p in root.findall(".//w:p", ns):
            texts = [t.text for t in p.findall(".//w:t", ns) if t.text]
            line = "".join(texts).strip()
            if line:
                paragraphs.append(line)
        full_text = clean_text("\n\n".join(paragraphs))
        yield Document(page_content=full_text, metadata=dict(self.base_metadata))


class HospitalMarkdownLoader(BaseLoader):
    """LangChain BaseLoader for Markdown (.md) and plain text (.txt) files."""

    def __init__(self, file_path: Path, base_metadata: dict[str, Any]) -> None:
        self.file_path = file_path
        self.base_metadata = base_metadata

    def lazy_load(self) -> Iterator[Document]:
        raw = self.file_path.read_text(encoding="utf-8", errors="replace")
        # Lightly clean markdown syntax while retaining headings and emphasis context
        text = re.sub(r"^#{1,6}\s+", "", raw, flags=re.MULTILINE)
        text = text.replace("**", "")
        full_text = clean_text(text)
        yield Document(page_content=full_text, metadata=dict(self.base_metadata))


class HospitalCSVLoader(BaseLoader):
    """LangChain BaseLoader for structured CSV schedules and reference tables."""

    def __init__(self, file_path: Path, base_metadata: dict[str, Any]) -> None:
        self.file_path = file_path
        self.base_metadata = base_metadata

    def lazy_load(self) -> Iterator[Document]:
        header_banner = (
            f"Policy Table: {self.base_metadata.get('title', self.file_path.name)} "
            f"(Document ID: {self.base_metadata.get('doc_id', 'N/A')}, "
            f"Version: {self.base_metadata.get('version', '1.0')}, "
            f"Effective Date: {self.base_metadata.get('effective_date', 'N/A')})"
        )
        rows_text: list[str] = [header_banner]
        with self.file_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row_idx, row in enumerate(reader, start=1):
                pairs = [
                    f"{k.strip()}: {v.strip()}"
                    for k, v in row.items()
                    if k and v is not None and str(v).strip()
                ]
                if pairs:
                    rows_text.append(f"Row {row_idx} | " + " | ".join(pairs))
        full_text = clean_text("\n".join(rows_text))
        yield Document(page_content=full_text, metadata=dict(self.base_metadata))


def get_loader_for_file(file_path: Path, metadata: dict[str, Any]) -> BaseLoader:
    """Factory returning the appropriate LangChain BaseLoader for a file."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return HospitalPDFLoader(file_path, metadata)
    if suffix == ".docx":
        return HospitalDocxLoader(file_path, metadata)
    if suffix in {".md", ".txt"}:
        return HospitalMarkdownLoader(file_path, metadata)
    if suffix == ".csv":
        return HospitalCSVLoader(file_path, metadata)
    raise ValueError(f"Unsupported file format: '{suffix}' for {file_path.name}")


# =============================================================================
# MANIFEST LOADING & CHUNKING PIPELINE
# =============================================================================

def load_metadata_manifest(
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    path = manifest_path or settings.metadata_manifest_path
    return json.loads(path.read_text(encoding="utf-8"))


def load_single_document(
    file_path: Path,
    metadata: dict[str, Any],
) -> list[Document]:
    """Load and clean a single file with its enriched metadata and SHA-256 hash."""
    enriched = dict(metadata)
    enriched["file_hash"] = compute_file_hash(file_path)
    enriched["file_format"] = file_path.suffix.lstrip(".").lower()
    enriched["filename"] = file_path.name
    loader = get_loader_for_file(file_path, enriched)
    return loader.load()


def load_all_documents(
    manifest_path: Path | None = None,
) -> list[Document]:
    """Load all documents defined in the metadata manifest using LangChain loaders."""
    manifest = load_metadata_manifest(manifest_path)
    loaded_docs: list[Document] = []
    for entry in manifest["documents"]:
        file_path = PROJECT_ROOT / entry["source"]
        if not file_path.exists():
            raise FileNotFoundError(f"Manifest document not found: {file_path}")
        loaded_docs.extend(load_single_document(file_path, entry))
    return loaded_docs


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> list[Document]:
    """
    Split loaded documents using LangChain RecursiveCharacterTextSplitter
    and attach deterministic chunk_id and chunking metadata to every chunk.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    all_chunks: list[Document] = []
    for doc in documents:
        raw_chunks = splitter.split_documents([doc])
        doc_id = doc.metadata.get("doc_id", doc.metadata.get("filename", "DOC"))
        total_for_doc = len(raw_chunks)
        for idx, chunk in enumerate(raw_chunks):
            chunk.metadata = dict(chunk.metadata)
            chunk.metadata["chunk_id"] = f"{doc_id}::chunk_{idx:03d}"
            chunk.metadata["chunk_index"] = idx
            chunk.metadata["chunk_count"] = total_for_doc
            chunk.metadata["chunk_size_config"] = chunk_size
            chunk.metadata["chunk_overlap_config"] = chunk_overlap
            all_chunks.append(chunk)
    return all_chunks
