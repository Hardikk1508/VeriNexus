"""Evidence acquisition: web search, PDF extraction, chunking."""

import hashlib
import logging
import os
import re
import threading
from collections import OrderedDict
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


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])|\n{2,}")


def _sentences(text: str, size: int) -> List[str]:
    """Sentence split; a "sentence" longer than size (menus, tables, unpunctuated
    web text) is cut into word runs of at most size chars."""
    out: List[str] = []
    for s in _SENTENCE_RE.split(text):
        s = " ".join(s.split())
        if not s:
            continue
        if len(s) <= size:
            out.append(s)
            continue
        run: List[str] = []
        for w in s.split():
            if run and len(" ".join(run)) + len(w) + 1 > size:
                out.append(" ".join(run))
                run = []
            run.append(w)
        if run:
            out.append(" ".join(run))
    return out


def chunk_text(
    text: str,
    source: Source,
    size: Optional[int] = None,
    overlap: Optional[int] = None,
) -> List[Chunk]:
    """Pack whole sentences into chunks of about `size` chars, with consecutive
    chunks sharing about `overlap` chars of trailing sentences.

    Sentence boundaries mean a key result sentence is never split across two
    chunks; the overlap keeps a sentence's neighbours (its subject, its units)
    in the same chunk at least once.
    """
    size = size or settings.CHUNK_CHARS
    overlap = overlap or settings.CHUNK_OVERLAP_CHARS
    sents = _sentences(clean(text), size)
    if not sents:
        return []

    chunks: List[Chunk] = []
    cur: List[str] = []
    fresh = 0  # sentences in cur not already emitted in the previous chunk
    pos = 0  # char offset of cur[0] in the joined text

    def emit():
        body = " ".join(cur)
        chunks.append(
            Chunk(
                chunk_id=f"{source.source_id}:{pos}:{_hash(body)}",
                text=body,
                source_id=source.source_id,
                title=source.title,
                url=source.url,
                domain=source.domain,
                kind=source.kind,
                offset=pos,
            )
        )

    for s in sents:
        if cur and len(" ".join(cur)) + 1 + len(s) > size:
            emit()
            keep: List[str] = []
            for prev in reversed(cur):  # carry trailing sentences as overlap
                if len(" ".join([prev] + keep)) > overlap:
                    break
                keep.insert(0, prev)
            pos += len(" ".join(cur[: len(cur) - len(keep)])) + 1
            cur, fresh = keep, 0
        cur.append(s)
        fresh += 1
    if fresh:
        emit()
    return chunks


# ------------------------------------------------------------------ web

_QUERY_STOP = {
    "according", "about", "which", "what", "where", "when", "does", "this", "that",
    "these", "those", "there", "their", "study", "paper", "document", "article",
    "report", "highest", "lowest", "values", "value", "support", "supports", "with",
    "from", "have", "between", "compared", "strongest", "most", "least",
    "part", "parts", "content",
}


def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def anchor_query(query: str, question: str) -> str:
    """Prefix a search query with the question's key terms if it shares none.

    A query that has lost the topic ("evidence numerical percentages good enough")
    still returns results — popular pages matching the generic words.
    """
    terms = [t for t in re.findall(r"[a-z0-9]+", question.lower())
             if len(t) > 3 and t not in _QUERY_STOP]
    if not terms or set(terms) & set(re.findall(r"[a-z0-9]+", query.lower())):
        return query
    return " ".join(dict.fromkeys(terms[:4])) + " " + query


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

    if question:
        queries = [anchor_query(q, question) for q in queries]

    def run(q: str):
        try:
            return q, cli.search(
                query=q,
                max_results=per_query,
                search_depth="advanced" if deep else "basic",
                include_raw_content=True,
                exclude_domains=settings.WEB_EXCLUDE_DOMAINS,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("tavily search failed for %r: %s", q, exc)
            return q, {}

    # Searches are independent network waits: run them together, not in turn.
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=max(1, min(len(queries), 6))) as pool:
        responses = list(pool.map(run, queries))

    # Words a passage must share with the question/queries to be worth embedding.
    want = {t for t in _tokens(" ".join([question] + queries)) if len(t) > 3 and t not in _QUERY_STOP}

    # Collect the candidates first, so the relevance check embeds the question and
    # every snippet in one call rather than one model run per result.
    items = []
    for q, res in responses:
        for item in res.get("results", []):
            url = item.get("url") or ""
            if not url or any(url == it[2] for it in items):
                continue
            body = clean(item.get("raw_content") or item.get("content") or "")
            if len(body.split()) < 40:
                continue
            items.append((q, item, url, body))

    rels = [1.0] * len(items)
    if question and items:
        from app.core.retrieval import embedder

        snippets = [f"{it.get('title') or ''} {it.get('content') or ''}" for _, it, _, _ in items]
        vecs = embedder().encode([question] + snippets)
        rels = [float(vecs[0] @ v) for v in vecs[1:]]

    for (q, item, url, body), rel in zip(items, rels):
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
        # Embedding is the slowest step (~30 chunks/s on CPU) and a full page
        # is 20-30 chunks, most of them navigation, footers and side topics.
        # Keep the page's chunks that share the most words with the question.
        if len(ch) > settings.WEB_CHUNKS_PER_PAGE:
            ranked = sorted(ch, key=lambda c: -len(want & set(_tokens(c.text))))
            keep = {c.chunk_id for c in ranked[: settings.WEB_CHUNKS_PER_PAGE]}
            ch = [c for c in ch if c.chunk_id in keep]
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
    """Rebuild one captioned table as
    (column names, [(row label, {col: value})], (top y, bottom y of the last row)).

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
    last_y = top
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
        last_y = max(w[3] for w in ln)
        for w in values:
            owner = [lf for lf in leaves if lf[0] <= w[0] + 2] or leaves[:1]
            rows[-1][1].setdefault(owner[-1][1], []).append(w[4])

    parsed = [(lab, {c: _cell_text(v) for c, v in cells.items()}) for lab, cells in rows if cells]
    return (cols, parsed, (top, last_y)) if parsed else None


def _cell_text(tokens: List[str]) -> str:
    """Join a cell's tokens, dropping significance letters ("0.73a") and putting a
    "±" that the layout placed on the SD line back between mean and SD."""
    parts = [_SIG_LETTERS_RE.sub(r"\1", t) for t in tokens if t != "±"]
    if "±" in tokens and len(parts) == 2:
        return f"{parts[0]} ± {parts[1]}"
    return " ".join(parts)


def pdf_tables(doc) -> Tuple[List[Tuple[int, str, str]], Dict[int, List[Tuple[float, float]]]]:
    """One sentence per table row and per table column, as (page, header, text),
    plus the y-span each parsed table occupies on its page (page index -> spans).

    Rows answer "what is X for the seed?"; columns answer "which part has the
    most X?" — the comparison questions users ask of a results table.
    """
    out: List[Tuple[int, str, str]] = []
    spans: Dict[int, List[Tuple[float, float]]] = {}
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
            cols, rows, span = parsed
            spans.setdefault(page.number, []).append(span)
            name = f"Table {num} ({title.rstrip('. ')})"
            for label, cells in rows:
                body = "; ".join(f"{c} = {cells[c]}" for c in cols if c in cells)
                out.append((page.number + 1, f"Table {num}, {label}", f"{name}. {label}: {body}."))
            for c in cols:
                body = "; ".join(f"{lab} = {cells[c]}" for lab, cells in rows if c in cells)
                if body:
                    out.append((page.number + 1, f"Table {num}, {c}", f"{name}. {c}: {body}."))
        out.extend(_ruled_tables(page, spans.setdefault(page.number, [])))
    return out, spans


def _ruled_tables(page, spans: List[Tuple[float, float]]) -> List[Tuple[int, str, str]]:
    """Tables drawn with ruling lines, via PyMuPDF's find_tables(). It finds
    nothing in unruled layouts (the caption parser above handles those); tables
    the caption parser already read are skipped. Appends the spans it reads."""
    out: List[Tuple[int, str, str]] = []
    try:
        found = page.find_tables().tables
    except Exception as exc:  # noqa: BLE001
        log.warning("find_tables failed on page %s: %s", page.number + 1, exc)
        return out
    for n, tab in enumerate(found, start=1):
        y0, y1 = tab.bbox[1], tab.bbox[3]
        if any(top <= (y0 + y1) / 2 <= bottom for top, bottom in spans):
            continue
        rows = [[clean(c or "").replace("\n", " ") for c in r] for r in tab.extract()]
        if len(rows) < 2 or len(rows[0]) < 2:
            continue
        header, name = rows[0], f"Table on page {page.number + 1}"
        for r in rows[1:]:
            body = "; ".join(f"{h} = {v}" for h, v in zip(header[1:], r[1:]) if h and v)
            if r[0] and body:
                out.append((page.number + 1, f"{name}, {r[0]}", f"{name}. {r[0]}: {body}."))
        spans.append((y0, y1))
    return out


def _page_prose(page, spans: List[Tuple[float, float]]) -> str:
    """Page text with parsed table bodies removed.

    Left in, a table's scattered cells ("± 0.06a 6.43 ± 0.21b ... Lysine 3.77")
    fill the chunk around it, and a key results sentence sharing that chunk
    stops matching any question. The tables are indexed separately as sentences.
    """
    if not spans:
        return page.get_text("text")
    keep = []
    for b in page.get_text("blocks"):
        mid = (b[1] + b[3]) / 2
        if b[6] == 0 and not any(top <= mid <= bottom for top, bottom in spans):
            keep.append(b[4])
    return "\n".join(keep)


# (path, mtime, size, name) -> parsed PDF. Every upload is read twice, by the
# pre-embed thread started at upload time and by the research run, usually at
# the same moment; the lock makes the second reader wait for the first's result.
_PDF_CACHE: "OrderedDict[tuple, Tuple[Source, List[Chunk]]]" = OrderedDict()
_PDF_CACHE_MAX = 8
_pdf_lock = threading.Lock()


def pdf_to_source(path: str, display_name: str) -> Tuple[Source, List[Chunk]]:
    """Extract a PDF into a Source plus its chunks. Page numbers preserved in offsets.

    Callers share the returned objects, so they must not modify them."""
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_mtime_ns, st.st_size, display_name)
    with _pdf_lock:
        hit = _PDF_CACHE.get(key)
        if hit is None:
            hit = _PDF_CACHE[key] = _parse_pdf(path, display_name)
            while len(_PDF_CACHE) > _PDF_CACHE_MAX:
                _PDF_CACHE.popitem(last=False)
        else:
            _PDF_CACHE.move_to_end(key)
    return hit


def _parse_pdf(path: str, display_name: str) -> Tuple[Source, List[Chunk]]:
    import fitz  # PyMuPDF

    doc = fitz.open(path)
    tables, spans = pdf_tables(doc)
    pages = []
    for i, page in enumerate(doc):
        txt = clean(_page_prose(page, spans.get(i, [])))
        if txt:
            pages.append(f"[page {i + 1}] {txt}")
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
