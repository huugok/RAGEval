"""Safe corpus inspection and heading-aware passage extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rageval.errors import NotFoundError, ValidationError
from rageval.models import sha256_text

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".mdx", ".txt", ".rst"}
_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


@dataclass(frozen=True, slots=True)
class CorpusDocument:
    """One readable text document inside the corpus root."""

    document_id: str
    relative_path: str
    path: Path
    content: str
    sha256: str


@dataclass(frozen=True, slots=True)
class CorpusPassage:
    """A paragraph/block inside a document with exact character offsets."""

    document_id: str
    section: str
    start: int
    end: int
    text: str


def _document_id_for(path: Path, root: Path) -> str:
    if path == root:
        return path.stem
    rel = path.relative_to(root)
    if len(rel.parts) == 1:
        return path.stem
    return str(rel.with_suffix("")).replace("\\", "/")


def load_corpus_documents(corpus_dir: str | Path) -> list[CorpusDocument]:
    """Load all supported text files under corpus_dir, blocking symlink escapes."""
    root = Path(corpus_dir).expanduser()
    if not root.exists():
        raise NotFoundError(
            f"corpus path not found: {root}",
            "pass a valid directory or file path with --corpus",
        )
    root_resolved = root.resolve()

    if root.is_file():
        candidates = [root]
    else:
        candidates = sorted(
            path
            for path in root.rglob("*")
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
            and path.resolve().is_relative_to(root_resolved)
        )

    documents: list[CorpusDocument] = []
    seen_ids: dict[str, int] = {}
    for path in candidates:
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        doc_id = _document_id_for(path, root)
        if doc_id in seen_ids:
            rel = str(path.relative_to(root)).replace("\\", "/") if path != root else path.name
            doc_id = rel
        seen_ids[doc_id] = 1
        rel_path = str(path.relative_to(root)).replace("\\", "/") if path != root else path.name
        documents.append(
            CorpusDocument(
                document_id=doc_id,
                relative_path=rel_path,
                path=path,
                content=content,
                sha256=sha256_text(content),
            )
        )

    if not documents:
        raise ValidationError(
            f"no supported text documents found in {root}",
            f"supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )
    return documents


def extract_passages(document: CorpusDocument, min_chars: int = 20) -> list[CorpusPassage]:
    """Extract non-heading text blocks with exact offsets and current Markdown section."""
    content = document.content
    passages: list[CorpusPassage] = []
    section_stack: list[str] = []
    block_lines: list[str] = []
    block_start: int | None = None
    offset = 0

    def flush(end_offset: int) -> None:
        nonlocal block_start
        if block_start is None or not block_lines:
            block_lines.clear()
            block_start = None
            return
        raw_block = "".join(block_lines)
        stripped = raw_block.strip()
        if len(stripped) >= min_chars:
            lead = len(raw_block) - len(raw_block.lstrip())
            start = block_start + lead
            end = start + len(stripped)
            passages.append(
                CorpusPassage(
                    document_id=document.document_id,
                    section=" > ".join(section_stack),
                    start=start,
                    end=end,
                    text=stripped,
                )
            )
        block_lines.clear()
        block_start = None

    for line in content.splitlines(keepends=True):
        stripped = line.strip()
        heading = _HEADING.match(stripped)
        if heading:
            flush(offset)
            level = len(heading.group(1))
            title = heading.group(2).strip()
            section_stack = [*section_stack[: level - 1], title]
        elif not stripped:
            flush(offset)
        else:
            if block_start is None:
                block_start = offset
            block_lines.append(line)
        offset += len(line)

    flush(len(content))
    return passages


def inspect_corpus(
    corpus_dir: str | Path,
    *,
    doc_id: str = "",
    max_passages: int = 50,
    min_chars: int = 20,
) -> dict[str, Any]:
    """Return a structured manifest and passage sample for the developer's coding model."""
    documents = load_corpus_documents(corpus_dir)
    if doc_id:
        key = doc_id.strip().casefold()
        matched = [
            doc
            for doc in documents
            if doc.document_id.casefold() == key
            or doc.relative_path.casefold() == key
            or doc.path.stem.casefold() == key
        ]
        if not matched:
            raise NotFoundError(
                f"document '{doc_id}' not found in corpus",
                "run 'rageval corpus inspect <corpus_dir>' without --doc to list document_ids",
            )
        selected = matched
    else:
        selected = documents

    doc_summaries: list[dict[str, Any]] = []
    passages_out: list[dict[str, Any]] = []
    total_passages = 0

    for doc in selected:
        passages = extract_passages(doc, min_chars=min_chars)
        total_passages += len(passages)
        doc_summaries.append(
            {
                "document_id": doc.document_id,
                "relative_path": doc.relative_path,
                "chars": len(doc.content),
                "passages": len(passages),
                "sha256": doc.sha256,
            }
        )
        for passage in passages:
            if len(passages_out) < max_passages:
                passages_out.append(
                    {
                        "document_id": passage.document_id,
                        "section": passage.section,
                        "start": passage.start,
                        "end": passage.end,
                        "text": passage.text,
                    }
                )

    return {
        "corpus": str(Path(corpus_dir).expanduser().resolve()),
        "document_count": len(selected),
        "total_passages": total_passages,
        "returned_passages": len(passages_out),
        "documents": doc_summaries,
        "passages": passages_out,
    }
