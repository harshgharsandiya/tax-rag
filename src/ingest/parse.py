"""Parse GST PDFs into structured, Chroma-ready chunks by document type."""

import json
import re
from pathlib import Path

import pymupdf

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")

MAX_TOKENS = 600
OVERLAP_TOKENS = 50

# Regexes for legal & document structure
RE_CHAPTER = re.compile(r"^CHAPTER\s+([IVXLCDM]+)[.\s]+(.+)$", re.I)
RE_SECTION = re.compile(r"^\*?\s*Section\s+(\d+[A-Z]{0,2})\.\s*(.+)$")
RE_RULE = re.compile(r"^\*?\s*Rule\s+(\d+[A-Z]{0,2})\.\s*(.+)$")
RE_SUBSECTION = re.compile(r"^(?:\d+\s*\[)?\((\d+[A-Z]?)\)\s")
RE_CLAUSE = re.compile(r"^(?:\d+\s*\[)?\(([a-z]{1,2})\)\s")
RE_SUBCLAUSE = re.compile(r"^(?:\d+\s*\[)?\((i{1,3}|iv|vi{0,3}|ix|x)\)\s")

RE_PARA = re.compile(r"^(\d{1,2})\.(?:\s+(.*))?$")
RE_SUBPARA = re.compile(r"^(\d{1,2}\.\d{1,2})(?:\s+(.*))?$")
RE_FAQ_Q = re.compile(r"^(?:Q(?:uestion)?\.?\s*)?(\d{1,3})[.:)]\s+(.+)$", re.I)
RE_PAGE_NOISE = re.compile(r"^Page\s+\d+\s+of\s+\d+$", re.I)
RE_CIRCULAR_REF = re.compile(r"\b\d{1,3}/\d{1,2}/\d{4}-GST\b")
RE_SUPERSEDE = re.compile(r"withdraw|supersed|rescind", re.I)


def _tokens(text: str) -> int:
    """Estimate token count (~4 chars per token) to keep chunking fast and dependency-free."""
    return len(text) // 4 + 1


def _pack_or_split(lines: list[tuple[int, str]], levels: list[re.Pattern]) -> list[list[tuple[int, str]]]:
    """Keep lines together if <= MAX_TOKENS; otherwise split at the next structural regex or window with overlap."""
    if _tokens("\n".join(line for _, line in lines)) <= MAX_TOKENS:
        return [lines]

    # Base case: no finer structural boundary left, so cut by line-level sliding window
    if not levels:
        chunks, cur = [], []
        for item in lines:
            if cur and _tokens("\n".join(x for _, x in cur + [item])) > MAX_TOKENS:
                chunks.append(cur)
                tail = []
                for prev in reversed(cur):
                    if _tokens("\n".join(x for _, x in [prev] + tail)) > OVERLAP_TOKENS:
                        break
                    tail.insert(0, prev)
                cur = tail
            cur.append(item)
        return chunks + [cur] if cur else chunks

    # Group lines at the current structural boundary (e.g., Subsection -> Clause -> Subclause)
    pattern, rest_levels = levels[0], levels[1:]
    groups: list[list[tuple[int, str]]] = [[]]
    for item in lines:
        if pattern.match(item[1]) and groups[-1]:
            groups.append([])
        groups[-1].append(item)

    # If this boundary never matched, skip straight to the next finer level
    if len(groups) == 1:
        return _pack_or_split(lines, rest_levels)

    # Pack small adjacent groups up to MAX_TOKENS; recurse into any oversized group
    chunks, cur = [], []
    for grp in groups:
        if _tokens("\n".join(x for _, x in grp)) > MAX_TOKENS:
            if cur:
                chunks.append(cur)
                cur = []
            chunks.extend(_pack_or_split(grp, rest_levels))
        elif cur and _tokens("\n".join(x for _, x in cur + grp)) > MAX_TOKENS:
            chunks.append(cur)
            cur = list(grp)
        else:
            cur.extend(grp)
    return chunks + [cur] if cur else chunks


def _clean_table(rows: list[list[str | None]]) -> list[list[str]]:
    """Normalize whitespace, escape Markdown pipes, and drop empty/single-row tables."""
    cleaned = [[(" ".join((c or "").split())).replace("|", "\\|") for c in r] for r in rows]
    cleaned = [r for r in cleaned if any(r)]
    return cleaned if len(cleaned) >= 2 else []


def _split_table_markdown(rows: list[list[str]]) -> list[str]:
    """Split a cleaned table into <= MAX_TOKENS Markdown chunks, repeating the header row on each part."""
    header, body = rows[0], rows[1:]
    head_md = "| " + " | ".join(header) + " |\n| " + " | ".join(["---"] * len(header)) + " |"
    head_toks = _tokens(head_md)

    parts, cur_rows, used = [], [], head_toks
    for row in body:
        row_md = "| " + " | ".join(row) + " |"
        cost = _tokens(row_md)
        if cur_rows and used + cost > MAX_TOKENS:
            parts.append(head_md + "\n" + "\n".join(cur_rows))
            cur_rows, used = [], head_toks
        cur_rows.append(row_md)
        used += cost
    if cur_rows:
        parts.append(head_md + "\n" + "\n".join(cur_rows))
    return parts


def extract_pages(pdf_path: Path) -> list[dict]:
    """Extract 1-based page numbers, plain text, and raw tables from every page of a PDF."""
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            tables = [t.extract() for t in page.find_tables().tables]
            pages.append({
                "page": page.number + 1,
                "text": page.get_text("text").strip(),
                "tables": tables,
            })
    return pages


# --- Chunking strategies per doc_type ----------------------------------------

def _chunk_statute(pages: list[dict], meta: dict, unit_re: re.Pattern, unit_label: str) -> list[dict]:
    """Chunk Acts/Rules: separate ToC, track Chapter metadata, and split each Section/Rule hierarchically."""
    doc_name = meta.get("doc_name", unit_label)
    toc_lines: list[tuple[int, str]] = []
    units: list[dict] = []
    chapter = ""
    current: dict | None = None

    for p in pages:
        page_num = p["page"]
        for raw_line in p["text"].splitlines():
            line = " ".join(raw_line.split())
            if not line:
                continue

            if m := RE_CHAPTER.match(line):
                chapter = f"Chapter {m.group(1).upper()} - {m.group(2).strip()}"
                continue

            if m := unit_re.match(line):
                title_part = re.split(r"\.?\s*[-–—]\s*", m.group(2), maxsplit=1)
                num, title = m.group(1), title_part[0].strip(" .")
                body_rest = title_part[1].strip() if len(title_part) > 1 else ""
                current = {
                    "chapter": chapter,
                    "section": f"{unit_label} {num}",
                    "section_title": title,
                    "lines": [(page_num, body_rest)] if body_rest else [],
                    "tables": [],
                }
                units.append(current)
                continue

            # Lines before the first Section/Rule belong to the Preamble / Table of Contents
            if current is None:
                toc_lines.append((page_num, line))
            else:
                current["lines"].append((page_num, line))

        if current is not None:
            for tbl in p["tables"]:
                if cleaned := _clean_table(tbl):
                    current["tables"].extend((page_num, md) for md in _split_table_markdown(cleaned))

    chunks: list[dict] = []
    if toc_lines:
        chunks.append({
            "text": f"{doc_name} > Table of Contents\n" + "\n".join(x for _, x in toc_lines),
            "metadata": {"section": "Table of Contents", "kind": "toc", "page": toc_lines[0][0], "page_end": toc_lines[-1][0]},
        })

    for u in units:
        prefix = " > ".join(filter(None, [doc_name, u["chapter"], u["section"], u["section_title"]]))
        base = {"chapter": u["chapter"], "section": u["section"], "section_title": u["section_title"]}
        if u["lines"]:
            for part in _pack_or_split(u["lines"], [RE_SUBSECTION, RE_CLAUSE, RE_SUBCLAUSE]):
                chunks.append({
                    "text": f"{prefix}\n" + "\n".join(x for _, x in part),
                    "metadata": {**base, "kind": "text", "page": part[0][0], "page_end": part[-1][0]},
                })
        for tbl_page, tbl_md in u["tables"]:
            chunks.append({
                "text": f"{prefix}\n{tbl_md}",
                "metadata": {**base, "kind": "table", "page": tbl_page, "page_end": tbl_page},
            })
    return chunks


def chunk_act(pages: list[dict], meta: dict) -> list[dict]:
    """Chunk Act PDFs: ToC -> Chapter -> Section -> Subsection -> Clause -> Subclause."""
    return _chunk_statute(pages, meta, RE_SECTION, "Section")


def chunk_rule(pages: list[dict], meta: dict) -> list[dict]:
    """Chunk Rule PDFs: ToC -> Chapter -> Rule -> Sub-rule -> Clause -> Subclause."""
    return _chunk_statute(pages, meta, RE_RULE, "Rule")


def chunk_circular(pages: list[dict], meta: dict) -> list[dict]:
    """Chunk CBIC Circulars by header + numbered paragraphs (1., 1.2, 2., ...), tables, and superseded refs."""
    doc_name = meta.get("doc_name", "Circular")
    full_text = "\n".join(p["text"] for p in pages)
    # Detect older circulars explicitly withdrawn/superseded in the same sentence
    superseded = sorted({
        ref for sent in re.split(r"[.;]\s+", full_text)
        if RE_SUPERSEDE.search(sent) for ref in RE_CIRCULAR_REF.findall(sent)
    } - {doc_name})

    paras: list[dict] = []
    header_lines: list[tuple[int, str]] = []
    header_tables: list[tuple[int, str]] = []
    current: dict | None = None
    seen_major: set[int] = set()

    for p in pages:
        page_num = p["page"]
        for raw_line in p["text"].splitlines():
            line = " ".join(raw_line.split())
            if not line or RE_PAGE_NOISE.match(line):
                continue

            m_para = RE_PARA.match(line)
            m_sub = RE_SUBPARA.match(line)
            major = int(m_para.group(1)) if m_para else (int(m_sub.group(1).split(".")[0]) if m_sub else None)

            # Start a new paragraph on 'N.' or on the first 'N.M' seen for a new major number
            if m_para or (m_sub and major not in seen_major):
                seen_major.add(major)  # type: ignore[arg-type]
                current = {"section": f"Para {major}", "lines": [(page_num, line)], "tables": []}
                paras.append(current)
            elif current is None:
                header_lines.append((page_num, line))
            else:
                current["lines"].append((page_num, line))

        for tbl in p["tables"]:
            if cleaned := _clean_table(tbl):
                target = current["tables"] if current is not None else header_tables
                target.extend((page_num, md) for md in _split_table_markdown(cleaned))

    chunks: list[dict] = []
    extra = {"superseded_refs": ",".join(superseded)} if superseded else {}
    if header_lines:
        for part in _pack_or_split(header_lines, []):
            chunks.append({
                "text": f"{doc_name} > Header\n" + "\n".join(x for _, x in part),
                "metadata": {"section": "Header", "kind": "preamble", "page": part[0][0], "page_end": part[-1][0], **extra},
            })
    for tbl_page, tbl_md in header_tables:
        chunks.append({
            "text": f"{doc_name} > Header\n{tbl_md}",
            "metadata": {"section": "Header", "kind": "table", "page": tbl_page, "page_end": tbl_page, **extra},
        })

    for para in paras:
        prefix = f"{doc_name} > {para['section']}"
        for part in _pack_or_split(para["lines"], [RE_SUBPARA]):
            chunks.append({
                "text": f"{prefix}\n" + "\n".join(x for _, x in part),
                "metadata": {"section": para["section"], "kind": "text", "page": part[0][0], "page_end": part[-1][0], **extra},
            })
        for tbl_page, tbl_md in para["tables"]:
            chunks.append({
                "text": f"{prefix}\n{tbl_md}",
                "metadata": {"section": para["section"], "kind": "table", "page": tbl_page, "page_end": tbl_page, **extra},
            })
    return chunks


def chunk_faq(pages: list[dict], meta: dict) -> list[dict]:
    """Chunk FAQ PDFs by keeping each Q&A pair together, splitting oversized answers with overlap."""
    doc_name = meta.get("doc_name", "FAQ")
    qas: list[dict] = []
    preamble: list[tuple[int, str]] = []
    current: dict | None = None

    for p in pages:
        page_num = p["page"]
        for raw_line in p["text"].splitlines():
            line = " ".join(raw_line.split())
            if not line or RE_PAGE_NOISE.match(line):
                continue

            if m := RE_FAQ_Q.match(line):
                current = {"section": f"Q{m.group(1)}", "question": line, "lines": [(page_num, line)], "tables": []}
                qas.append(current)
            elif current is None:
                preamble.append((page_num, line))
            else:
                current["lines"].append((page_num, line))

        if current is not None:
            for tbl in p["tables"]:
                if cleaned := _clean_table(tbl):
                    current["tables"].extend((page_num, md) for md in _split_table_markdown(cleaned))

    chunks: list[dict] = []
    if preamble:
        chunks.append({
            "text": f"{doc_name} > Intro\n" + "\n".join(x for _, x in preamble),
            "metadata": {"section": "Intro", "kind": "preamble", "page": preamble[0][0], "page_end": preamble[-1][0]},
        })

    for qa in qas:
        prefix = f"{doc_name} > {qa['section']}"
        for part in _pack_or_split(qa["lines"], []):
            chunks.append({
                "text": f"{prefix}\n" + "\n".join(x for _, x in part),
                "metadata": {"section": qa["section"], "kind": "text", "page": part[0][0], "page_end": part[-1][0]},
            })
        for tbl_page, tbl_md in qa["tables"]:
            chunks.append({
                "text": f"{prefix} > {qa['question']}\n{tbl_md}",
                "metadata": {"section": qa["section"], "kind": "table", "page": tbl_page, "page_end": tbl_page},
            })
    return chunks


def chunk_rate(pages: list[dict], meta: dict) -> list[dict]:
    """Chunk Rate Notifications: preamble + cross-page merged tables split by row budget with repeated headers."""
    doc_name = meta.get("doc_name", "Rate Notification")
    chunks: list[dict] = []

    if pages and pages[0]["text"]:
        lines = [(pages[0]["page"], line) for line in pages[0]["text"].splitlines() if line.strip()]
        for part in _pack_or_split(lines, []):
            chunks.append({
                "text": f"{doc_name} > Notification Text\n" + "\n".join(x for _, x in part),
                "metadata": {"section": "Notification Text", "kind": "preamble", "page": part[0][0], "page_end": part[-1][0]},
            })

    # Merge consecutive same-column tables across page breaks before row-splitting
    merged_tables: list[dict] = []
    for p in pages:
        for tbl in p["tables"]:
            cleaned = _clean_table(tbl)
            if not cleaned:
                continue
            prev = merged_tables[-1] if merged_tables else None
            if prev and p["page"] == prev["page_end"] + 1 and len(cleaned[0]) == len(prev["rows"][0]):
                body = cleaned[1:] if cleaned[0] == prev["rows"][0] else cleaned
                prev["rows"].extend(body)
                prev["page_end"] = p["page"]
            else:
                merged_tables.append({"rows": cleaned, "page": p["page"], "page_end": p["page"]})

    for idx, tbl in enumerate(merged_tables, start=1):
        for md in _split_table_markdown(tbl["rows"]):
            chunks.append({
                "text": f"{doc_name} > Rate Schedule {idx}\n{md}",
                "metadata": {"section": f"Rate Schedule {idx}", "kind": "table", "page": tbl["page"], "page_end": tbl["page_end"]},
            })
    return chunks


def chunk_guide(pages: list[dict], meta: dict) -> list[dict]:
    """Chunk Return Filing Guides by numbered headings/questions, falling back to overlapping windows + tables."""
    doc_name = meta.get("doc_name", "Guide")
    sections: list[dict] = []
    current: dict | None = None

    for p in pages:
        page_num = p["page"]
        for raw_line in p["text"].splitlines():
            line = " ".join(raw_line.split())
            if not line or RE_PAGE_NOISE.match(line):
                continue

            if m := RE_FAQ_Q.match(line):
                current = {"section": f"Section {m.group(1)}", "lines": [(page_num, line)], "tables": []}
                sections.append(current)
            else:
                if current is None:
                    current = {"section": "Overview", "lines": [], "tables": []}
                    sections.append(current)
                current["lines"].append((page_num, line))

        if current is not None:
            for tbl in p["tables"]:
                if cleaned := _clean_table(tbl):
                    current["tables"].extend((page_num, md) for md in _split_table_markdown(cleaned))

    chunks: list[dict] = []
    for sec in sections:
        prefix = f"{doc_name} > {sec['section']}"
        for part in _pack_or_split(sec["lines"], [RE_SUBPARA]):
            chunks.append({
                "text": f"{prefix}\n" + "\n".join(x for _, x in part),
                "metadata": {"section": sec["section"], "kind": "text", "page": part[0][0], "page_end": part[-1][0]},
            })
        for tbl_page, tbl_md in sec["tables"]:
            chunks.append({
                "text": f"{prefix}\n{tbl_md}",
                "metadata": {"section": sec["section"], "kind": "table", "page": tbl_page, "page_end": tbl_page},
            })
    return chunks


CHUNKERS = {
    "act": chunk_act,
    "rule": chunk_rule,
    "circular": chunk_circular,
    "faq": chunk_faq,
    "rate": chunk_rate,
    "guide": chunk_guide,
}


# --- Pipeline ----------------------------------------------------------------

def parse_pdf(pdf_path: Path, doc_id: str, meta: dict) -> dict:
    """Extract pages, run the doc_type chunker, and attach flat Chroma-safe metadata to every chunk."""
    doc_type = meta.get("doc_type") or pdf_path.parent.name
    pages = extract_pages(pdf_path)
    raw_chunks = CHUNKERS[doc_type](pages, meta)

    base_meta = {
        "doc_id": doc_id,
        "doc_type": doc_type,
        "doc_name": meta.get("doc_name", pdf_path.stem),
        "date": meta.get("date"),
        "topic": meta.get("topic"),
        "source_url": meta.get("source_url"),
    }

    # Chroma metadata only accepts flat primitives (str, int, float, bool) — no None or nested dicts
    chunks = []
    for idx, ch in enumerate(raw_chunks):
        merged = {**base_meta, **ch.get("metadata", {})}
        flat_meta = {k: v for k, v in merged.items() if v not in (None, "")}
        chunks.append({
            "chunk_id": f"{doc_id}#{idx:04d}",
            "text": ch["text"],
            "metadata": flat_meta,
        })

    return {**base_meta, "num_pages": len(pages), "num_chunks": len(chunks), "chunks": chunks}


def save_json(data: dict, out_path: Path) -> None:
    """Write parsed document and flat chunks to JSON, creating parent folders if needed."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def run(pdf_path: Path | None = None) -> None:
    """Parse one PDF (if given) or all PDFs in data/raw/ and save JSONs to data/processed/."""
    sources = json.loads((RAW_DIR / "sources.json").read_text(encoding="utf-8"))
    pdfs = [pdf_path] if pdf_path else sorted(RAW_DIR.rglob("*.pdf"))

    for pdf in pdfs:
        rel = pdf.relative_to(RAW_DIR).as_posix()
        meta = sources.get(rel, {})
        result = parse_pdf(pdf, rel, meta)
        out = OUT_DIR / f"{pdf.stem}.json"
        save_json(result, out)
        print(f"Saved {out} ({result['num_chunks']} chunks)")


if __name__ == "__main__":
    # run(RAW_DIR / "act/cgst_act_2017_jk_extension.pdf")
    run()
