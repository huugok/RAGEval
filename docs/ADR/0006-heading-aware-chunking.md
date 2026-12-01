# ADR-0006: Heading-aware chunking with bounded overlap

- Status: Accepted
- Date: 2026-12-01

## Context

Chunks are the unit of retrieval and citation. Splitting only by character count
breaks sections and tables, while splitting only by heading creates chunks far
larger than a useful context window.

## Decision

`HeadingAwareChunker` first parses the document into structural blocks
(headings, paragraphs, lists, tables, code, image references). Consecutive
blocks in the same section are accumulated up to `chunk_size` characters;
oversized blocks are split on sentence boundaries and then word boundaries.
A bounded `overlap` is carried between chunks. Section paths and block kinds
are stored in chunk metadata, and chunk IDs are content-addressed.

## Consequences

- Facts spanning a boundary remain retrievable through overlap.
- Citations can name the source section, not only the document.
- Re-chunking with different parameters produces new IDs, so the index must be
  rebuilt; the manifest guards provider changes but not chunking parameters.
  Adding chunking parameters to the manifest is a follow-up.

## Alternatives

- **Fixed-size character windows**: rejected — loses tables and section context.
- **One chunk per heading**: rejected — unbounded sizes hurt reranking and cost.
