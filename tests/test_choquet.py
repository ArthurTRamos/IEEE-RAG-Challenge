"""Contracts for the four-channel submission ranking."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.retrieval import CorpusStructure, _choquet, rank_chunks


class ChoquetTests(unittest.TestCase):
    def test_document_fields(self):
        chunks = [{"document_id": "A", "document_title": "Cryogenic Beam Monitor",
                   "text": "irrelevant"}]
        chunks.extend({"document_id": "B", "text": text} for text in
                      ["short", "", "Quench protection", "", "Cryogenic Beam Monitor"])
        structure = CorpusStructure(chunks)
        for question, expected in [("cryogenic  beam MONITOR", [1, 0, 0, 0, 0, 0]),
                                   ("quench protection", [0, 1, 1, 1, 1, 1])]:
            np.testing.assert_array_equal(structure.document_scores(question, chunks), expected)

    def test_reference_and_adjacency_edges(self):
        chunks = [{"document_id": doc, "text": text} for doc, text in
                  [("A", "Fig. 1"), ("A", "none"), ("A", "Figure 1"), ("B", "Fig. 1")]]
        structure = CorpusStructure(chunks)
        self.assertEqual(structure.graph[0][1]["weight"], 0.6)
        self.assertEqual(structure.graph[0][2]["weight"], 1)
        self.assertEqual(structure.graph.degree(3), 0)
        scores = structure.graph_scores(np.array([1., 0., 0., 0.]))
        self.assertGreater(scores[2], scores[3])
        np.testing.assert_array_equal(structure.graph_scores(np.zeros(4)), np.zeros(4))

    def test_frequent_reference_keeps_only_adjacency(self):
        chunks = [{"document_id": "A", "text": "Table 1"} for _ in range(13)]
        structure = CorpusStructure(chunks)
        self.assertEqual(structure.graph.number_of_edges(), 12)
        self.assertEqual(structure.graph[0][1]["weight"], 0.6)

    def test_pagerank_nonconvergence(self):
        import networkx as nx

        chunks = [{"document_id": "A", "text": ""} for _ in range(2)]
        structure = CorpusStructure(chunks)
        with patch.object(nx, "pagerank", side_effect=nx.PowerIterationFailedConvergence(100)):
            np.testing.assert_array_equal(structure.graph_scores(np.ones(2)), [0, 0])

    def test_integral(self):
        # Upper sets for the first row are all channels and the dense singleton.
        values = [[0.8, 0.2, 0.2, 0.2], [0, 1, 0, 0], [1, 1, 1, 1]]
        np.testing.assert_allclose(_choquet(values), [0.2 + 0.6 * 0.52, 0.69, 1])

    def test_stable_tie_without_edges(self):
        chunks = [{"document_id": doc, "text": ""} for doc in ("B", "A")]
        lexical = Mock()
        lexical.scores.return_value = np.ones(2)
        ranking = rank_chunks(chunks, np.ones(2), "", "choquet", lexical)
        self.assertEqual([r["document_id"] for r in ranking], ["B", "A"])
        self.assertEqual([r["score"] for r in ranking], [0, 0])
