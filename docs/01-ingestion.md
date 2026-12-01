# 1. Ingestion & Structure-Aware Chunking

**File**: [src/ingest/parse.py](../src/ingest/parse.py)

## Why Not Fixed 500-Token Chunks?

Legal documents (Acts, Rules, Circulars, Rate Tables) break mid-sentence or mid-proviso if you slice every 500 tokens blindly. Losing `"Provided that..."` or separating a table row from its column header changes the legal meaning.

## Step-by-Step Flow

1. **Load Source Metadata** (`data/raw/sources.json`):
   Every PDF is tagged with `doc_type`, `doc_name`, `date`, `topic`, and `source_url`.
2. **Extract Pages & Tables** (`extract_pages()`):
   Uses `pymupdf` (`page.get_text("text")` + `page.find_tables()`) to extract page numbers, text, and raw tables page by page.
3. **Dispatch by `doc_type`** (`CHUNKERS[doc_type]`):
   Each document type uses a strategy tailored to its layout:
   - **`act` / `rule`** (`_chunk_statute`):
     - Separates the **Table of Contents** (`kind: "toc"`) so it isn't mixed with legal provisions (and is skipped during indexing).
     - Tracks `Chapter` as parent metadata.
     - Splits at `Section N.` / `Rule N.`. If a section fits within `MAX_TOKENS = 600`, it stays **1 chunk**.
     - If larger, `_pack_or_split()` splits recursively: **Subsection `(1)` → Clause `(a)` → Subclause `(i)` → overlapping line window (`OVERLAP_TOKENS = 50`)**.
   - **`circular`** (`chunk_circular`):
     - Separates the circular header/subject, splits by numbered paragraphs (`1.`, `1.2`, `2.`, ...), and detects `superseded_refs` (e.g., Circular 248/05/2025 withdrawing Point 6 of Circular 238/32/2024).
   - **`faq`** (`chunk_faq`):
     - Keeps each `Q & A` pair together as a single chunk.
   - **`rate`** (`chunk_rate`):
     - Merges multi-page rate tables across page breaks, then splits by row budget while **repeating column headers** on every chunk.
   - **`guide`** (`chunk_guide`):
     - Splits return-filing guides by numbered headings/questions, falling back to overlapping windows for long narrative sections.
4. **Context Prefix & Chroma-Safe Metadata** (`parse_pdf()`):
   - Prepends a breadcrumb to every chunk (e.g., `CGST Act, 2017 > Chapter V - INPUT TAX CREDIT > Section 16 > Eligibility...`).
   - Strips `None`/empty fields so all metadata values are flat primitives (`str`, `int`, `float`, `bool`) accepted by ChromaDB.
