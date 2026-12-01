"""Document parsing into typed blocks with structural metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from rageval.domain import Document

BlockKind = Literal["heading", "paragraph", "list", "table", "code", "image"]


@dataclass(frozen=True, slots=True)
class Block:
    """A structural unit of a parsed document."""

    text: str
    kind: BlockKind
    section_path: tuple[str, ...] = ()
    metadata: dict[str, str] | None = None

    @property
    def is_indexable(self) -> bool:
        return self.kind != "image" or bool(self.text)


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    document: Document
    blocks: tuple[Block, ...]


@runtime_checkable
class DocumentParser(Protocol):
    name: str

    def parse(self, document: Document) -> ParsedDocument: ...


_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_FENCE = re.compile(r"^\s*(```|~~~)(\w*)\s*$")
_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_SEPARATOR = re.compile(r"^\s*\|?[\s:-]+\|[\s|:-]*$")


class MarkdownParser:
    """Parses Markdown into headings, paragraphs, lists, tables and images."""

    name = "markdown"

    def parse(self, document: Document) -> ParsedDocument:
        blocks: list[Block] = []
        section: list[str] = []
        paragraph: list[str] = []
        list_items: list[str] = []
        table_rows: list[str] = []
        code_lines: list[str] = []
        code_lang = ""
        in_code = False

        def flush_paragraph() -> None:
            if paragraph:
                text = " ".join(" ".join(paragraph).split())
                if text:
                    blocks.append(Block(text, "paragraph", tuple(section)))
                paragraph.clear()

        def flush_list() -> None:
            if list_items:
                blocks.append(Block("\n".join(list_items), "list", tuple(section)))
                list_items.clear()

        def flush_table() -> None:
            if table_rows:
                blocks.append(
                    Block("\n".join(table_rows), "table", tuple(section), {"format": "markdown"})
                )
                table_rows.clear()

        def flush_code() -> None:
            nonlocal code_lang, in_code
            in_code = False
            if code_lines:
                blocks.append(
                    Block(
                        "\n".join(code_lines),
                        "code",
                        tuple(section),
                        {"language": code_lang} if code_lang else None,
                    )
                )
                code_lines.clear()
                code_lang = ""

        for raw_line in document.content.splitlines():
            line = raw_line.rstrip()

            if in_code:
                if _FENCE.match(line):
                    flush_code()
                else:
                    code_lines.append(raw_line)
                continue

            fence = _FENCE.match(line)
            if fence:
                flush_paragraph()
                flush_list()
                flush_table()
                code_lang = fence.group(2)
                in_code = True
                continue

            heading = _HEADING.match(line)
            if heading:
                flush_paragraph()
                flush_list()
                flush_table()
                level = len(heading.group(1))
                title = heading.group(2).strip()
                section = [*section[: level - 1], title]
                blocks.append(Block(title, "heading", tuple(section)))
                continue

            if _TABLE_ROW.match(line):
                flush_paragraph()
                flush_list()
                if not _SEPARATOR.match(line):
                    table_rows.append(line.strip())
                continue
            flush_table()

            if re.match(r"^\s*([-*+]|\d+\.)\s+", line):
                flush_paragraph()
                list_items.append(line.strip())
                continue
            flush_list()

            if not line.strip():
                flush_paragraph()
                continue

            for match in _IMAGE.finditer(line):
                alt, path = match.groups()
                blocks.append(
                    Block(
                        alt,
                        "image",
                        tuple(section),
                        {"asset_path": path, "kind": "image_reference"},
                    )
                )
            stripped = _IMAGE.sub("", line).strip()
            if stripped:
                paragraph.append(stripped)

        flush_paragraph()
        flush_list()
        flush_table()
        flush_code()
        return ParsedDocument(document, tuple(blocks))


class PlainTextParser:
    """Parses plain text into paragraph blocks (also used as a fallback)."""

    name = "text"

    def parse(self, document: Document) -> ParsedDocument:
        blocks = [
            Block(text, "paragraph")
            for text in re.split(r"\n\s*\n", document.content)
            if text.strip()
        ]
        return ParsedDocument(document, tuple(blocks))


def parser_for(document: Document) -> DocumentParser:
    suffix = document.source_uri.rsplit(".", 1)[-1].casefold()
    return MarkdownParser() if suffix in {"md", "markdown", "mdx"} else PlainTextParser()
