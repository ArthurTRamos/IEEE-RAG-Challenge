"""Corpus indexing and dense, lexical, RRF and Choquet retrieval.

No generative model is imported or loaded here. Chunking and context selection
retain the starter kit's character-based overlap and first-overflow stopping rule.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from functools import lru_cache
from pathlib import Path
import re
import time
import unicodedata

import numpy as np

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
MAX_CONTEXT_TOKENS = 10_000
EMBED_MODEL_PATH = Path(__file__).parent / "embed_model"
DOCLING_MODELS_PATH = Path(__file__).parent / "docling_models"
SPACY_MODEL_PATH = Path(__file__).parent / "spacy_model"  # en_core_web_sm 3.8.0


@dataclass
class RetrievalIndex:
    chunks: list[dict]
    embeddings: np.ndarray
    embedder: object
    documents: list[str]
    failures: list[dict]
    build_seconds: float
    lexical_index: object = None
    structure: "CorpusStructure | None" = None


def _fold(text):
    """Case-fold and strip diacritics: 'Café' -> 'cafe'."""
    text = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in text if not unicodedata.combining(c))


@lru_cache(maxsize=1)
def _nlp():
    """Tagger + lemmatizer only; parser and NER are not needed for lemmas."""
    import spacy
    return spacy.load(SPACY_MODEL_PATH, exclude=["parser", "ner"])


def lexical_tokens_many(texts):
    """Lemmatized, stopword-free, folded words/numbers for each text."""
    return [[t for tok in doc if not tok.is_stop
             for t in re.findall(r"\w+", _fold(tok.lemma_))]
            for doc in _nlp().pipe(texts, batch_size=256)]


def lexical_tokens(text):
    return lexical_tokens_many([text])[0]


class BM25Retriever:
    def __init__(self, chunks, k1=1.25, b=0.75):
        from rank_bm25 import BM25Okapi

        if not np.isfinite(k1) or k1 <= 0 or not np.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("BM25 requires finite k1 > 0 and 0 <= b <= 1")
        self.k1, self.b = k1, b
        tokens = lexical_tokens_many(chunk["text"] for chunk in chunks)
        if not any(tokens):
            raise ValueError("BM25 corpus has no lexical tokens")
        self.model = BM25Okapi(tokens, k1=k1, b=b)

    def scores(self, question):
        # rank-bm25 divides 0/0 for lexically empty chunks when b=1. Their
        # contribution is zero: no query term occurs. Keep such chunks in the
        # corpus statistics so existing configurations retain identical scores.
        with np.errstate(divide="ignore", invalid="ignore"):
            values = np.asarray(self.model.get_scores(lexical_tokens(question)))
        values[np.asarray(self.model.doc_len) == 0] = 0.0
        if not np.isfinite(values).all():
            raise ValueError("BM25 produced non-finite scores for nonempty chunks")
        return values


REFERENCE = re.compile(
    r"\b(table|fig(?:ure)?|eq(?:uation)?|theorem|algorithm|section)\.?\s*"
    r"\(?(\d+[a-z]?)\b", re.IGNORECASE,
)
DENSITIES = np.array([0.52, 0.69, 0.18, 0.43])  # dense, BM25, document, graph


def _normalized_text(text):
    return " ".join(text.casefold().split())


def _unit_scores(values):
    values = np.asarray(values, dtype=np.float64)
    span = np.ptp(values)
    return (values - values.min()) / span if span > 0 else np.zeros_like(values)


class CorpusStructure:
    """Document openings and weighted intra-document edges, reused across questions."""

    def __init__(self, chunks):
        import networkx as nx

        self.fields = {}
        self.graph = nx.Graph()
        references = defaultdict(list)
        previous = {}
        counts = defaultdict(int)
        for i, chunk in enumerate(chunks):
            doc = chunk["document_id"]
            if doc not in self.fields:
                self.fields[doc] = [_normalized_text(chunk.get("document_title") or "")]
            if counts[doc] < 4:
                self.fields[doc].append(_normalized_text(chunk["text"][:600]))
            counts[doc] += 1
            self.graph.add_node(i)
            if doc in previous:
                self.graph.add_edge(previous[doc], i, weight=0.6)
            previous[doc] = i
            for kind, number in REFERENCE.findall(chunk["text"].lower()):
                canonical = {"figure": "fig", "equation": "eq"}.get(kind, kind)
                nodes = references[doc, canonical, number]
                if not nodes or nodes[-1] != i:
                    nodes.append(i)
        for nodes in references.values():
            if len(nodes) <= 12:
                self.graph.add_weighted_edges_from((a, b, 1.0) for a, b in combinations(nodes, 2))

    def document_scores(self, question, chunks):
        from rapidfuzz import fuzz

        query = _normalized_text(question)
        scores = {doc: max((fuzz.partial_ratio(query, field) for field in fields
                            if len(field) >= 8), default=0.0)
                  for doc, fields in self.fields.items()}
        return _unit_scores([scores[c["document_id"]] for c in chunks])

    def graph_scores(self, seeds):
        import networkx as nx

        top = np.argsort(-seeds, kind="stable")[:12]
        personalization = {int(i): seeds[i] for i in top if seeds[i] > 0}
        if personalization and self.graph.number_of_edges():
            try:
                scores = nx.pagerank(self.graph, alpha=0.80, personalization=personalization,
                                     max_iter=100, tol=1e-4)
                return _unit_scores([scores[i] for i in range(len(seeds))])
            except nx.PowerIterationFailedConvergence:
                pass
        return np.zeros_like(seeds)


@lru_cache(maxsize=1)
def _choquet_lambda():
    from scipy.optimize import brentq

    # These four singleton capacities sum to more than one, so lambda is negative.
    return brentq(lambda x: np.prod(1 + x * DENSITIES) - (1 + x), -1.0, -1e-8)


def _choquet(channels):
    """Integrate ascending score increments against their upper-set capacities."""
    channels = np.asarray(channels, dtype=np.float64)
    lam = _choquet_lambda()
    order = np.argsort(channels, axis=1)
    levels = np.take_along_axis(channels, order, axis=1)
    products = np.cumprod((1 + lam * DENSITIES[order])[:, ::-1], axis=1)[:, ::-1]
    capacities = (products - 1) / lam
    return (np.diff(levels, prepend=0.0, axis=1) * capacities).sum(axis=1)


def rank_chunks(chunks, dense_scores, question, method="dense", lexical_index=None,
                rrf_k=60, dense_weight=1.0, bm25_weight=1.0, structure=None):
    """Rank chunks using the selected method. RRF uses only positive BM25 matches.

    No fixed top-k candidate cutoff. BM25 zero/negative scores contribute no
    lexical vote. Stable lexical/fusion ties follow canonical chunk order.
    The dense sort retains the original NumPy default for baseline equivalence.
    """
    if method not in {"dense", "bm25", "hybrid", "choquet"}:
        raise ValueError(f"Unknown retrieval method: {method}")
    if not np.isfinite(rrf_k) or rrf_k <= 0:
        raise ValueError("RRF constant must be finite and positive")
    if (not np.isfinite([dense_weight, bm25_weight]).all()
            or min(dense_weight, bm25_weight) < 0 or dense_weight + bm25_weight <= 0):
        raise ValueError("RRF weights must be finite, nonnegative and not both zero")
    lexical_scores = None
    if method != "dense":
        if lexical_index is None:
            raise ValueError("BM25 index is required for lexical/hybrid retrieval")
        lexical_scores = lexical_index.scores(question)
    if method == "dense":
        scores = np.asarray(dense_scores)
        order = np.argsort(-scores)
    elif method == "bm25":
        scores = lexical_scores
        order = np.argsort(-scores, kind="stable")
    elif method == "choquet":
        structure = structure or CorpusStructure(chunks)
        dense = _unit_scores(np.maximum(dense_scores, 0))
        lexical = _unit_scores(np.maximum(lexical_scores, 0))
        document = structure.document_scores(question, chunks)
        graph = structure.graph_scores((dense + lexical) / 2)
        scores = _choquet(np.column_stack((dense, lexical, document, graph)))
        order = np.argsort(-scores, kind="stable")
    else:
        scores = np.zeros(len(chunks), dtype=np.float64)
        dense_order = np.argsort(-np.asarray(dense_scores))
        lexical_order = np.argsort(-lexical_scores, kind="stable")
        positive_order = lexical_order[lexical_scores[lexical_order] > 0]
        for channel, weight in ((dense_order, dense_weight), (positive_order, bm25_weight)):
            scores[channel] += weight / (rrf_k + np.arange(1, len(channel) + 1))
        order = np.argsort(-scores, kind="stable")
    ranking = []
    for rank, i in enumerate(order, 1):
        row = {**chunks[int(i)], "rank": rank, "score": float(scores[i])}
        if dense_scores is not None:
            row["dense_score"] = float(dense_scores[i])
        if lexical_scores is not None:
            row["bm25_score"] = float(lexical_scores[i])
        ranking.append(row)
    return ranking


def discover_pdfs(corpus_dir):
    root = Path(corpus_dir)
    if not root.is_dir():
        raise ValueError(f"Corpus directory does not exist: {root}")
    paths = sorted(root.rglob("*.pdf"))
    if not paths:
        raise ValueError(f"No PDFs found under {root}")
    ids = [path.stem for path in paths]
    if len(ids) != len(set(ids)):
        raise ValueError("PDF stems must be unique document IDs")
    return paths


def _chunk_markdown(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, current = [], ""
    for para in paragraphs:
        if current and len(current) + len(para) + 2 > chunk_size:
            chunks.append(current)
            current = current[-overlap:] + "\n\n" + para if overlap else para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        chunks.append(current)
    return chunks


# Docling without table structure collapses each table into one cell: "| ... |\n|---|".
ONE_CELL_TABLE = re.compile(r"^\|[^|\n]*\|\n\|-+\|$", re.M)
PLUMBER_SETTINGS = {"vertical_strategy": "text", "horizontal_strategy": "text"}
# Docling without formula enrichment exports each display formula as this placeholder.
FORMULA_GAP = "<!-- formula-not-decoded -->"
UNMAPPED_GLYPH = re.compile(r"\(cid:\d+\)|[\ue000-\uf8ff]")  # big operators with no Unicode


def _export_markdown(document, pdf_path):
    """Docling markdown; collapsed tables and undecoded formulas are re-read by
    pdfplumber inside Docling's bbox."""
    text = document.export_to_markdown()
    tables = [t for t in document.tables if t.data.num_cols <= 1]
    formulas = [t for t in document.texts if t.label == "formula" and t.orig and not t.text]
    if text.count(FORMULA_GAP) != len(formulas):
        formulas = []  # placeholders cannot be paired with items: leave them untouched
    if not (tables and ONE_CELL_TABLE.search(text)) and not formulas:
        return text
    import pdfplumber

    with pdfplumber.open(pdf_path) as pdf:
        pending = iter(tables)  # markdown and document items share reading order

        def replace(match):
            rows = _plumber_rows(pdf, next(pending, None))
            return _to_markdown(rows) if rows else match.group(0)
        text = ONE_CELL_TABLE.sub(replace, text)
        pending = iter(formulas)
        return re.sub(re.escape(FORMULA_GAP),
                      lambda m: _plumber_formula(pdf, next(pending)) or m.group(0), text)


def _crop(pdf, item):
    prov = item.prov[0]
    page = pdf.pages[prov.page_no - 1]
    box = prov.bbox.to_top_left_origin(page.height)
    return page.crop((box.l, box.t, box.r, box.b), strict=False)


def _plumber_rows(pdf, table):
    if table is None or not table.prov:
        return None
    table = _crop(pdf, table).find_table(PLUMBER_SETTINGS)
    # Same grid as extract_table; x_tolerance=1 only restores spaces inside small-font cells.
    rows = table.extract(x_tolerance=1) if table else None
    return rows if rows and any(cell for row in rows for cell in row) else None


def _plumber_formula(pdf, formula):
    if not formula.prov:
        return None
    raw = _crop(pdf, formula).extract_text(x_tolerance=1) or ""
    return " ".join(UNMAPPED_GLYPH.sub(" ", raw).split()) or None


def _to_markdown(rows):
    rows = [[(cell or "").replace("\n", " ").strip() for cell in row] for row in rows]
    rows = [row for row in rows if any(row)]
    rows.insert(1, ["---"] * len(rows[0]))
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def build_index(corpus_dir, embed_model_path=EMBED_MODEL_PATH,
                docling_models_path=DOCLING_MODELS_PATH):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from sentence_transformers import SentenceTransformer

    started = time.perf_counter()
    pdfs = discover_pdfs(corpus_dir)
    options = PdfPipelineOptions(artifacts_path=str(docling_models_path),
                                 do_ocr=False, do_table_structure=False)
    converter = DocumentConverter(format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    embedder = SentenceTransformer(str(embed_model_path), device=None,
                                  local_files_only=True)
    chunks, failures = [], []
    for pdf in pdfs:
        try:
            document = converter.convert(str(pdf)).document
            title = next((item.text for item in document.texts
                          if item.label == "title" and item.text.strip()), "")
            if not title and document.texts and document.texts[0].label == "section_header":
                title = document.texts[0].text
            text = _export_markdown(document, pdf)
            del document
            parts = _chunk_markdown(text)
            if not parts:
                raise ValueError("PDF produced no text chunks")
        except Exception as exc:
            failures.append({"document_id": pdf.stem, "error": str(exc)})
            print(f"[rag] skipping {pdf.name}: {exc}", flush=True)
            continue
        for number, part in enumerate(parts):
            chunks.append({"chunk_id": f"{pdf.stem}.pdf#{number}",
                           "document_id": pdf.stem, "document_title": title,
                           "source_path": pdf.relative_to(corpus_dir).as_posix(),
                           "text": part})
    if not chunks:
        raise ValueError("Corpus produced no text chunks")
    embeddings = embedder.encode([chunk["text"] for chunk in chunks],
                                normalize_embeddings=True,
                                show_progress_bar=False, batch_size=64)
    return RetrievalIndex(chunks, np.asarray(embeddings, dtype=np.float32),
                          embedder, [pdf.stem for pdf in pdfs], failures,
                          time.perf_counter() - started)


def retrieve(question, index, tokenizer=None, max_tokens=MAX_CONTEXT_TOKENS,
             method="dense", k1=1.25, b=0.75, rrf_k=60,
             dense_weight=1.0, bm25_weight=1.0):
    """Return the full ranking and, when tokenized, the actual baseline context.

    The budget counts chunk text only, as in the starter kit. Headers, question
    and chat template are not included. The oversized-first-chunk fallback is
    the original approximate character truncation, not a strict token limit.
    """
    similarities = None
    if method != "bm25":
        query = index.embedder.encode([question], normalize_embeddings=True,
                                  show_progress_bar=False)[0]
        similarities = index.embeddings @ query
    if method != "dense" and (index.lexical_index is None or
                               (index.lexical_index.k1, index.lexical_index.b) != (k1, b)):
        index.lexical_index = BM25Retriever(index.chunks, k1, b)
    if method == "choquet" and index.structure is None:
        index.structure = CorpusStructure(index.chunks)
    ranking = rank_chunks(index.chunks, similarities, question, method,
                          index.lexical_index, rrf_k, dense_weight, bm25_weight, index.structure)
    return select_context(ranking, tokenizer, max_tokens)


def select_context(ranking, tokenizer=None, max_tokens=MAX_CONTEXT_TOKENS,
                   token_counts=None):
    """Apply the same baseline context policy to any ranked chunk list."""
    if max_tokens <= 0:
        raise ValueError("Context budget must be positive")
    if tokenizer is None:
        return {"chunks": ranking, "selected_chunks": None, "context": None}
    selected, used = [], 0
    for chunk in ranking:
        n = token_counts.get(chunk["chunk_id"]) if token_counts is not None else None
        if n is None:
            n = len(tokenizer.encode(chunk["text"]))
        if used + n > max_tokens:
            if not selected and n > 0:
                text = chunk["text"][:int(len(chunk["text"]) * max_tokens / n)]
                selected.append({**chunk, "text": text, "truncated": True})
            break
        selected.append({**chunk, "truncated": False})
        used += n
    body = "\n\n".join(f"[Fragment {i}]\n{c['text']}"
                         for i, c in enumerate(selected, 1))
    context = (f"Context extracted from a blind search over the corpus:\n\n{body}\n\n---\n\n"
               if selected else "")
    return {"chunks": ranking, "selected_chunks": selected, "context": context}
