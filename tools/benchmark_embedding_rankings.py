#!/usr/bin/env python3
"""Compare dense and RRF rankings against matching chunk and document qrels."""

import argparse
from collections import defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
import time
from types import SimpleNamespace

import numpy as np

from compare_embeddings import (BM25_B, BM25_K1, EMBED_MODEL_PATH, RRF_BM25_WEIGHT,
                                RRF_DENSE_WEIGHT, RRF_K, BM25Retriever, encode_chunks, rank_chunks)
from evaluate_retrieval import load_judgments, scores
from judge_chunks import load_inputs
from prepare_evaluation import ROOT, fingerprint, prepare, write_json


CUTOFFS = (20, 40)
METRICS = ("ndcg", "recall_ge1", "recall_ge2", "hit_ge1", "hit_ge2")
COVERAGE = ("distinct_docs", "docs_grade_1", "docs_grade_2", "docs_with_evidence",
            "docs_with_direct_evidence")
METHODS = ("dense", "hybrid")
ENCODERS = ("minilm-l6-v2", "arctic-embed-xs")
LIMITS = (256, 512)
SEARCH_PREFIX = "Represent this sentence for searching relevant passages: "
ADDITIONAL_ENCODERS = (
    ("e5-small-v2", "query: ", "passage: ", "mean"),
    ("bge-small-en-v1.5", SEARCH_PREFIX, "", "cls"),
    ("openscholar-retriever", "", "", "contriever"),
)


class OpenScholarEncoder:
    """Apply Contriever's masked mean pooling to the published BERT checkpoint."""

    def __init__(self, model_path):
        import torch
        from transformers import AutoTokenizer, BertModel

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model, loading = BertModel.from_pretrained(model_path, add_pooling_layer=False,
                                                   local_files_only=True, output_loading_info=True)
        if loading["missing_keys"] or loading["mismatched_keys"]:
            raise ValueError(f"OpenScholar checkpoint does not match BERT: {loading}")
        self.model = model.to(self.device).eval()
        self.max_seq_length = 512

    def encode(self, texts, batch_size=64):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)
        embeddings = np.empty((len(texts), self.model.config.hidden_size), dtype=np.float32)
        with self.torch.inference_mode():
            for start in range(0, len(order), batch_size):
                batch = order[start:start + batch_size]
                inputs = self.tokenizer([texts[i] for i in batch], padding=True, truncation=True,
                                        max_length=self.max_seq_length, return_tensors="pt").to(self.device)
                hidden = self.model(**inputs).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1)
                pooled = hidden.masked_fill(~mask.bool(), 0).sum(dim=1) / mask.sum(dim=1)
                embeddings[batch] = pooled.float().cpu().numpy()
        return embeddings


def unit_vectors(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def load_chunk_qrels(folder, catalog, chunk_digest, doc_qrels):
    validation = json.loads((folder / "validation.json").read_text(encoding="utf-8"))
    path = folder / "qrels.txt"
    if (validation["chunk_set_sha256"] != chunk_digest
            or validation["qrels_sha256"] != fingerprint(path)["sha256"]):
        raise ValueError("Chunk qrels do not match the exported Markdown and validation hashes")
    qrels = {qid: {} for qid in doc_qrels}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            qid, _, cid, value = line.split()
            grade = int(value)
            if cid not in catalog or grade not in (0, 1, 2) or cid in qrels[qid]:
                raise ValueError(f"Invalid chunk qrel: {line.strip()}")
            if grade and not doc_qrels[qid][catalog[cid][0]]:
                raise ValueError(f"Positive chunk in grade-zero document: {line.strip()}")
            qrels[qid][cid] = grade
    if any(grades.keys() != catalog.keys() for grades in qrels.values()):
        raise ValueError("Chunk qrels must cover the whole corpus for each question")
    return qrels


def cutoff_metrics(ranking, qrels, cutoff):
    row = scores(ranking, qrels, cutoff)
    for threshold in (1, 2):
        recall = row[f"recall_ge{threshold}"]
        row[f"hit_ge{threshold}"] = int(recall > 0) if recall is not None else None
    return {metric: row[metric] for metric in METRICS}


def evaluate_ranking(ranking, catalog, chunks, docs):
    document_ranking = list(dict.fromkeys(catalog[cid][0] for cid in ranking))
    top40 = ranking[:40]
    present = list(dict.fromkeys(catalog[cid][0] for cid in top40))
    evidence = {catalog[cid][0] for cid in top40 if chunks[cid] >= 1}
    direct = {catalog[cid][0] for cid in top40 if chunks[cid] == 2}
    coverage = {
        "distinct_docs": len(present),
        "docs_grade_1": sum(docs[doc] == 1 for doc in present),
        "docs_grade_2": sum(docs[doc] == 2 for doc in present),
        "docs_with_evidence": len(evidence),
        "docs_with_direct_evidence": len(direct),
        "documents": [{"document_id": doc, "document_grade": docs[doc],
                       "chunk_evidence": doc in evidence, "direct_chunk_evidence": doc in direct}
                      for doc in present],
    }
    metrics = {unit: {str(k): cutoff_metrics(order, qrels, k) for k in CUTOFFS}
               for unit, order, qrels in (("chunk", ranking, chunks), ("document", document_ranking, docs))}
    return {**metrics, "coverage_in_top40_chunks": coverage}


def average(values):
    defined = [value for value in values if value is not None]
    return mean(defined) if defined else None


def summarize(encoder, limit, method, records):
    rows = []
    domains = sorted({row["domain"] for row in records})
    for domain in ("ALL", *domains):
        selected = [r for r in records if domain == "ALL" or r["domain"] == domain]
        row = {"encoder": encoder, "limit": limit, "method": method, "domain": domain,
               "questions": len(selected)}
        for unit in ("chunk", "document"):
            for k in CUTOFFS:
                for metric in METRICS:
                    row[f"{unit}_{metric}@{k}"] = average([r[unit][str(k)][metric] for r in selected])
        for metric in COVERAGE:
            row[f"top40_{metric}"] = average([r["coverage_in_top40_chunks"][metric] for r in selected])
        rows.append(row)
    return rows


def document_changes(baseline, candidate):
    changes = []
    for before, after in zip(baseline, candidate, strict=True):
        if before["id"] != after["id"]:
            raise ValueError("Question order changed between rankings")
        sets = []
        for row in (before, after):
            top40 = row["coverage_in_top40_chunks"]["documents"]
            sets.append({
                "grade_1": {r["document_id"] for r in top40 if r["document_grade"] == 1},
                "grade_2": {r["document_id"] for r in top40 if r["document_grade"] == 2},
                "with_chunk_evidence": {r["document_id"] for r in top40 if r["chunk_evidence"]},
            })
        entries = {}
        for label, ids in sets[0].items():
            gained, lost = sets[1][label] - ids, ids - sets[1][label]
            if gained or lost:
                entries[label] = {"added": sorted(gained), "removed": sorted(lost)}
        if entries:
            changes.append({"id": before["id"], "domain": before["domain"], **entries})
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--qrels", type=Path, required=True)
    models = parser.add_mutually_exclusive_group(required=True)
    models.add_argument("--arctic-model", type=Path, help="Run the MiniLM and Arctic reference encoders")
    models.add_argument("--models-dir", type=Path, help="Directory containing E5, BGE and OpenScholar")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        parser.error("Output directory must be empty")

    from sentence_transformers import SentenceTransformer

    started = time.perf_counter()
    questions, judgments, sources = prepare(ROOT / "data/pdfs")
    doc_qrels = load_judgments(judgments)
    reviewed_questions, catalog, chunk_digest = load_inputs(args.export)
    if any(reviewed_questions[str(q["id"])]["question"] != q["question"] for q in questions):
        raise ValueError("Question text differs between the two qrels")
    chunk_qrels = load_chunk_qrels(args.qrels, catalog, chunk_digest, doc_qrels)
    chunks = [{"chunk_id": cid, "document_id": doc, "text": text} for cid, (doc, text) in catalog.items()]
    print(f"Indexing {len(chunks)} matched chunks and {len(questions)} questions", flush=True)
    lexical = BM25Retriever(chunks, BM25_K1, BM25_B)
    lexical_cache = {q["question"]: lexical.scores(q["question"]) for q in questions}
    cached = SimpleNamespace(scores=lexical_cache.__getitem__)

    if args.models_dir:
        configs = [(name, args.models_dir / name, query, passage, pooling)
                   for name, query, passage, pooling in ADDITIONAL_ENCODERS]
    else:
        configs = [(ENCODERS[0], EMBED_MODEL_PATH, "", "", "mean"),
                   (ENCODERS[1], args.arctic_model, SEARCH_PREFIX, "", "cls")]

    summary, results, encoder_runs = [], {}, []
    for name, model_path, query_prefix, passage_prefix, pooling in configs:
        contriever = pooling == "contriever"
        if contriever:
            encoder = OpenScholarEncoder(model_path)
        else:
            encoder = SentenceTransformer(str(model_path), device=None, local_files_only=True)
        weights = fingerprint(model_path / ("pytorch_model.bin" if contriever else "model.safetensors"))
        download = model_path / "download.json"
        revision = json.loads(download.read_text(encoding="utf-8")) if download.is_file() else None
        encoded_chunks = chunks if not passage_prefix else [
            {**chunk, "text": passage_prefix + chunk["text"]} for chunk in chunks]
        names = (name, f"{name}-dot") if contriever else (name,)
        for limit in LIMITS:
            encoder.max_seq_length = limit
            tick = time.perf_counter()
            if contriever:
                raw_embeddings = encoder.encode([c["text"] for c in encoded_chunks])
                embeddings = unit_vectors(raw_embeddings)
            else:
                embeddings = encode_chunks(encoded_chunks, encoder)
            encoder_runs.append({"encoder": name, "limit": limit, "device": str(encoder.device),
                                 "weights": weights, "embedding_seconds": time.perf_counter() - tick,
                                 "query_prefix": query_prefix, "passage_prefix": passage_prefix,
                                 "pooling": "masked_mean" if contriever else pooling,
                                 "embedding_dimension": embeddings.shape[1], "snapshot": revision,
                                 "scoring": {variant: ("cosine" if variant == name else "raw_dot_product")
                                             for variant in names}})
            records, rankings = defaultdict(list), defaultdict(list)
            for q in questions:
                qid, question = str(q["id"]), q["question"]
                if contriever:
                    vector = encoder.encode([query_prefix + question])[0]
                    dense_scores = (embeddings @ unit_vectors(vector), raw_embeddings @ vector)
                else:
                    vector = encoder.encode([query_prefix + question], normalize_embeddings=True,
                                            show_progress_bar=False)[0]
                    dense_scores = (embeddings @ vector,)
                base = {"id": q["id"], "domain": q["domain"]}
                for variant, dense in zip(names, dense_scores, strict=True):
                    for method in METHODS:
                        key = (variant, limit, method)
                        rows = rank_chunks(chunks, dense, question, method, cached,
                                           RRF_K, RRF_DENSE_WEIGHT, RRF_BM25_WEIGHT)
                        ranking = [row["chunk_id"] for row in rows]
                        rankings[key].append({**base, "chunk_ids": ranking})
                        records[key].append({**base, **evaluate_ranking(
                            ranking, catalog, chunk_qrels[qid], doc_qrels[qid])})
            for (variant, _, method), rows in records.items():
                key = (variant, limit, method)
                path = output / f"{variant}-{limit}" / method
                write_json(path / "ranking.json", {"questions": rankings[key]})
                write_json(path / "metrics-by-question.json", rows)
                summary.extend(summarize(variant, limit, method, rows))
                results[key] = rows
            print(f"Finished {name}-{limit} on {encoder.device}", flush=True)
        del encoder

    names = list(dict.fromkeys(name for name, _, _ in results))
    pairs = [((e, k, "dense"), (e, k, "hybrid")) for e in names for k in LIMITS]
    pairs += [((e, 256, m), (e, 512, m)) for e in names for m in METHODS]
    pairs += [((a, k, m), (b, k, m)) for a, b in combinations(names, 2) for k in LIMITS for m in METHODS]
    write_json(output / "document-changes.json", [
        {"baseline": before, "candidate": after, "questions": document_changes(results[before], results[after])}
        for before, after in pairs])
    write_json(output / "summary.json", summary)
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    write_json(output / "manifest.json", {
        "elapsed_seconds": time.perf_counter() - started, "chunks": len(catalog),
        "questions": len(questions), "documents": sources["document_count"],
        "sources": {**sources["sources"], "export": fingerprint(args.export / "manifest.json"),
                    "chunk_qrels": fingerprint(args.qrels / "qrels.txt"),
                    "retrieval": fingerprint(ROOT / "src/retrieval.py"), "benchmark": fingerprint(__file__)},
        "chunk_set_sha256": chunk_digest, "encoders": encoder_runs,
        "rrf": {"k": RRF_K, "dense_weight": RRF_DENSE_WEIGHT, "bm25_weight": RRF_BM25_WEIGHT,
                "bm25_k1": BM25_K1, "bm25_b": BM25_B},
        "metrics": {"chunk_cutoffs": CUTOFFS, "document_cutoffs": CUTOFFS,
                    "document_order": "First occurrence in the full ranked chunk list",
                    "distinct_document_coverage": "Within the first 40 ranked chunks",
                    "aggregation": "Macro mean over questions with a defined denominator",
                    "hit": "One if at least one relevant item appears, zero if none, null if no relevant items"},
    })


if __name__ == "__main__":
    main()
