"""Evidence acquisition: web search, PDF extraction, chunking."""

import hashlib
import logging
import re
from typing import Dict, List, Optional, Tuple

from app.config import settings
from app.core.scoring import domain_of, source_authority
from app.schemas import Chunk, Source

log = logging.getLogger("verinexus.ingest")

_tavily = None


def tavily():
    global _tavily
    if _tavily is None:
        from tavily import TavilyClient

        if not settings.TAVILY_API_KEY:
            raise RuntimeError("TAVILY_API_KEY is not set.")
        _tavily = TavilyClient(api_key=settings.TAVILY_API_KEY)
    return _tavily


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()[:16]


_WS_RE = re.compile(r"[ \t\r\f\v]+")
_NL_RE = re.compile(r"\n{3,}")


def clean(text: str) -> str:
    text = _WS_RE.sub(" ", text or "")
    text = _NL_RE.sub("\n\n", text)
    return text.strip()


# ------------------------------------------------------------------ chunking


def chunk_text(
    text: str,
    source: Source,
    words: Optional[int] = None,
    overlap: Optional[int] = None,
) -> List[Chunk]:
    """Sliding word-window chunking with overlap.

    Word windows rather than sentence splitting: verification needs chunks that are
    long enough to carry a full premise, and sentence splitters fragment numeric and
    tabular content badly.
    """
    words = words or settings.CHUNK_WORDS
    overlap = overlap or settings.CHUNK_OVERLAP
    tokens = clean(text).split()
    if not tokens:
        return []

    step = max(words - overlap, 1)
    chunks: List[Chunk] = []
    for start in range(0, len(tokens), step):
        window = tokens[start : start + words]
        if len(window) < 25 and chunks:
            break
        body = " ".join(window)
        chunks.append(
            Chunk(
                chunk_id=f"{source.source_id}:{start}:{_hash(body)}",
                text=body,
                source_id=source.source_id,
                title=source.title,
                url=source.url,
                domain=source.domain,
                kind=source.kind,
                offset=start,
            )
        )
        if start + words >= len(tokens):
            break
    return chunks


# ------------------------------------------------------------------ web


def web_search(
    queries: List[str],
    per_query: Optional[int] = None,
    deep: bool = False,
    question: str = "",
) -> Tuple[List[Source], List[Chunk]]:
    """Run searches and return (sources, chunks), deduplicated by URL.

    With a question, results whose title + snippet are not about it are dropped:
    Tavily always returns *something*, so a query that lost its topic otherwise
    fills the pool with popular unrelated pages.
    """
    per_query = per_query or settings.RESULTS_PER_QUERY
    seen_urls: Dict[str, Source] = {}
    all_chunks: List[Chunk] = []
    cli = tavily()
    qvec = None
    if question:
        from app.core.retrieval import embedder

        qvec = embedder().encode([question])[0]

    for q in queries:
        try:
            res = cli.search(
                query=q,
                max_results=per_query,
                search_depth="advanced" if deep else "basic",
                include_raw_content=True,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("tavily search failed for %r: %s", q, exc)
            continue

        for item in res.get("results", []):
            url = item.get("url") or ""
            if not url or url in seen_urls:
                continue
            body = item.get("raw_content") or item.get("content") or ""
            body = clean(body)
            if len(body.split()) < 40:
                continue
            if qvec is not None:
                snippet = f"{item.get('title') or ''} {item.get('content') or ''}"
                rel = float(qvec @ embedder().encode([snippet])[0])
                if rel < settings.WEB_RELEVANCE_MIN:
                    log.info("dropped off-topic result %.2f %s (query %r)", rel, url, q)
                    continue

            dom = domain_of(url)
            src = Source(
                source_id=f"S{_hash(url)}",
                title=clean(item.get("title") or dom)[:200],
                url=url,
                domain=dom,
                kind="web",
                authority=source_authority(dom, "web"),
            )
            # cap very long pages so one source cannot dominate the pool
            words = body.split()
            if len(words) > 4000:
                body = " ".join(words[:4000])

            ch = chunk_text(body, src)
            if not ch:
                continue
            src.chunk_count = len(ch)
            seen_urls[url] = src
            all_chunks.extend(ch)

    return list(seen_urls.values()), all_chunks


# ------------------------------------------------------------------ pdf


_CAPTION_RE = re.compile(r"^\s*Table\s+(\d+)\s*\n(.+)", re.S)
_NUM_RE = re.compile(r"^[-\u2212]?\d+(?:[.,]\d+)?[a-z]{0,3}\*?$")
_SIG_LETTERS_RE = re.compile(r"(\d)[a-z]{1,3}\b")


def _group_lines(words: list, tol: float = 3.0) -> List[list]:
    """Cluster PyMuPDF words into visual lines by their top y."""
    lines: List[list] = []
    for w in sorted(words, key=lambda w: (w[1], w[0])):
        if lines and w[1] - lines[-1][0][1] <= tol:
            lines[-1].append(w)
        else:
            lines.append([w])
    return [sorted(line, key=lambda w: w[0]) for line in lines]


def _header_cells(line: list, min_x: float, gap: float = 4.0) -> List[list]:
    """Merge horizontally adjacent words into [x0, text] cells, right of min_x."""
    cells: List[list] = []
    last_x1 = None
    for w in line:
        if w[0] < min_x:
            continue
        if cells and w[0] - last_x1 < gap:
            cells[-1][1] += " " + w[4]
        else:
            cells.append([w[0], w[4]])
        last_x1 = w[2]
    return cells


def _parse_table(page, top: float, bottom: float):
    """Rebuild one captioned table as (column names, [(row label, {col: value})]).

    Plain text extraction scatters a table cell by cell, so "Seed", "Protein" and
    "24.69" end up far apart and no chunk carries all three. Values in these
    layouts sit left-aligned under their column header, so each value is mapped to
    the header whose left edge is closest at or before it. Returns None when the
    region does not look like a table.
    """
    import fitz

    words = page.get_text("words", clip=fitz.Rect(0, top, page.rect.width, bottom))
    lines = _group_lines(words)
    is_num = lambda w: bool(_NUM_RE.match(w[4]))  # noqa: E731
    first = next((i for i, ln in enumerate(lines) if sum(map(is_num, ln)) >= 2), None)
    if not first:
        return None
    value_x = min(w[0] for ln in lines[first:first + 6] for w in ln if is_num(w))

    head = [c for c in (_header_cells(ln, value_x - 2) for ln in lines[:first]) if c]
    if not head:
        return None
    leaf_i = max(range(len(head)), key=lambda i: (len(head[i]), i))
    leaves = [[x, name] for x, name in head[leaf_i]]
    for cells in head[leaf_i + 1:]:  # wrapped header text, e.g. "Wet" / "basis"
        for x, text in cells:
            near = min(leaves, key=lambda lf: abs(lf[0] - x))
            if abs(near[0] - x) < 5:
                near[1] += " " + text
    for cells in head[:leaf_i]:  # group headers spanning several leaf columns
        for leaf in leaves:
            owners = [t for x, t in cells if x <= leaf[0] + 2]
            if owners:
                leaf[1] = owners[-1] + " " + leaf[1]
    leaves.sort()
    cols = [name for _, name in leaves]

    rows: List[Tuple[str, Dict[str, List[str]]]] = []
    for ln in lines[first:]:
        label = [w[4] for w in ln if w[0] < value_x - 2 and not is_num(w)]
        values = [w for w in ln if w[0] >= value_x - 2]
        if len(label) > 6 or (len(ln) > 10 and sum(map(is_num, ln)) < 2):
            break  # footnote or body prose below the table
        if label and rows and not rows[-1][1]:
            rows[-1] = (rows[-1][0] + " " + " ".join(label), rows[-1][1])
        elif label:
            rows.append((" ".join(label), {}))
        if not rows:
            continue
        for w in values:
            owner = [lf for lf in leaves if lf[0] <= w[0] + 2] or leaves[:1]
            rows[-1][1].setdefault(owner[-1][1], []).append(w[4])

    parsed = [(lab, {c: _cell_text(v) for c, v in cells.items()}) for lab, cells in rows if cells]
    return (cols, parsed) if parsed else None


def _cell_text(tokens: List[str]) -> str:
    """Join a cell's tokens, dropping significance letters ("0.73a") and putting a
    "±" that the layout placed on the SD line back between mean and SD."""
    parts = [_SIG_LETTERS_RE.sub(r"\1", t) for t in tokens if t != "±"]
    if "±" in tokens and len(parts) == 2:
        return f"{parts[0]} ± {parts[1]}"
    return " ".join(parts)


def pdf_tables(doc) -> List[Tuple[int, str, str]]:
    """One sentence per table row and per table column, as (page, header, text).

    Rows answer "what is X for the seed?"; columns answer "which part has the
    most X?" — the comparison questions users ask of a results table.
    """
    out: List[Tuple[int, str, str]] = []
    for page in doc:
        caps = []
        for b in page.get_text("blocks"):
            m = _CAPTION_RE.match(b[4])
            if m:
                caps.append((b[1], b[3], m.group(1), clean(m.group(2)).replace("\n", " ")))
        caps.sort()
        for i, (_, cap_bottom, num, title) in enumerate(caps):
            bottom = caps[i + 1][0] if i + 1 < len(caps) else page.rect.height
            try:
                parsed = _parse_table(page, cap_bottom, bottom)
            except Exception as exc:  # noqa: BLE001
                log.warning("table %s on page %s unreadable: %s", num, page.number + 1, exc)
                continue
            if not parsed:
                continue
            cols, rows = parsed
            name = f"Table {num} ({title.rstrip('. ')})"
            for label, cells in rows:
                body = "; ".join(f"{c} = {cells[c]}" for c in cols if c in cells)
                out.append((page.number + 1, f"Table {num}, {label}", f"{name}. {label}: {body}."))
            for c in cols:
                body = "; ".join(f"{lab} = {cells[c]}" for lab, cells in rows if c in cells)
                if body:
                    out.append((page.number + 1, f"Table {num}, {c}", f"{name}. {c}: {body}."))
    return out


def pdf_to_source(path: str, display_name: str) -> Tuple[Source, List[Chunk]]:
    """Extract a PDF into a Source plus its chunks. Page numbers preserved in offsets."""
    import fitz  # PyMuPDF

    doc = fitz.open(path)
    pages = []
    for i, page in enumerate(doc):
        txt = clean(page.get_text("text"))
        if txt:
            pages.append(f"[page {i + 1}] {txt}")
    tables = pdf_tables(doc)
    doc.close()

    body = "\n\n".join(pages)
    src = Source(
        source_id=f"U{_hash(display_name + str(len(body)))}",
        title=display_name,
        url=f"upload://{display_name}",
        domain=f"upload/{display_name}",
        kind="upload",
        authority=source_authority("", "upload"),
    )
    chunks = chunk_text(body, src)
    for n, (page_no, header, text) in enumerate(tables):
        text = f"[page {page_no}] {text}"
        chunks.append(
            Chunk(
                chunk_id=f"{src.source_id}:t{n}:{_hash(text)}",
                text=text,
                source_id=src.source_id,
                # The " · " suffix marks a table chunk; retrieval matches question
                # words against this header (see EvidenceStore._search_uploads).
                title=f"{display_name} · {header}",
                url=src.url,
                domain=src.domain,
                kind="upload",
                offset=-1 - n,
            )
        )
    src.chunk_count = len(chunks)
    return src, chunks
