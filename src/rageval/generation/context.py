"""Context serialization with stable, citable identifiers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from rageval.domain import Document, Evidence

SYSTEM_PROMPT = """You answer using only the provided evidence.
Cite every claim with its chunk id in square brackets, e.g. [abc123].
If the evidence does not support an answer, say you do not know.
Never use outside knowledge."""


class ContextBuilder:
    """Renders evidence as numbered blocks with source identity."""

    def __init__(
        self,
        documents: Mapping[str, Document],
        max_chars: int = 6000,
        prompt_template: str = "",
    ) -> None:
        self.documents = documents
        self.max_chars = max_chars
        self.prompt_template = prompt_template

    def render(self, evidence: Sequence[Evidence]) -> str:
        blocks: list[str] = []
        used = 0
        for item in evidence:
            document = self.documents.get(item.hit.chunk.document_id)
            source = document.source_uri if document else item.hit.chunk.document_id
            section = " > ".join(item.hit.chunk.section_path)
            header = f"[{item.hit.chunk.id}] source={source}"
            if section:
                header += f" section={section}"
            block = f"{header}\n{item.excerpt.strip()}"
            if used + len(block) > self.max_chars:
                if not blocks:
                    blocks.append(block[: self.max_chars].rstrip() + "…")
                break
            blocks.append(block)
            used += len(block)
        return "\n\n".join(blocks)

    def prompt(self, query: str, evidence: Sequence[Evidence]) -> str:
        context = self.render(evidence)
        if self.prompt_template:
            return self.prompt_template.replace("{{QUESTION}}", query).replace(
                "{{EVIDENCE}}", context
            )
        return (
            f"Question: {query}\n\nEvidence:\n{context}\n\n"
            "Answer with inline [chunk_id] citations."
        )
