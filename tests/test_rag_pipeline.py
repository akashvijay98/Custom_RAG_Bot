import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import rag_bot.rag.pipeline as rag


def state(**updates):
    value = {
        "original_query": "Who recorded Rudebox?",
        "resolved_query": "Who recorded Rudebox?",
        "clarification": "",
        "query_complexity": "",
        "sub_queries": ["Rudebox", "Robbie Williams"],
        "retrieved_docs": [],
        "reranked_docs": [],
        "top_score": 0.0,
        "evidence_sufficient": False,
        "retry_count": 0,
        "bridge_expanded": False,
        "final_answer": "",
    }
    value.update(updates)
    return value


class RagPipelineTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.log_directory = Path(directory.name)
        env = patch.dict(rag.os.environ, {"RETRIEVAL_LOG_DIR": directory.name})
        env.start()
        self.addCleanup(env.stop)

    def test_logs_each_query_with_full_content_and_metadata(self):
        content = "evidence" * 400
        store = SimpleNamespace(similarity_search=lambda query, k: [
            SimpleNamespace(page_content=content, metadata={"page": 7})
        ])
        with patch.object(rag, "vector_store", store), patch.object(
            rag, "catalog_similarity_search", return_value=["catalog evidence"]
        ):
            rag.retrieve_documents(state(request_id="request-1"))
        records = [json.loads(path.read_text()) for path in self.log_directory.glob("*.json")]
        records = [record for record in records if record.get("event") == "retrieval"]
        self.assertEqual(len(records), 2)
        self.assertEqual({r["search_query"] for r in records}, {"Rudebox", "Robbie Williams"})
        for record in records:
            self.assertEqual(record["request_id"], "request-1")
            self.assertEqual(record["legacy_chunks"][0]["content"], content)
            self.assertEqual(record["legacy_chunks"][0]["metadata"], {"page": 7})
            self.assertEqual(record["catalog_chunks"][0]["rank"], 1)

    def test_logs_failed_catalog_search_before_propagating_error(self):
        with patch.object(rag, "vector_store", SimpleNamespace(similarity_search=lambda *a, **kw: [])), patch.object(
            rag, "catalog_similarity_search", side_effect=ValueError("search failed")
        ):
            with self.assertRaises(ValueError):
                rag.retrieve_documents(state())
        record = json.loads(next(self.log_directory.glob("*.json")).read_text())
        self.assertEqual(record["errors"]["catalog"], "search failed")

    def test_log_write_failure_does_not_break_retrieval(self):
        with patch.object(rag.Path, "mkdir", side_effect=PermissionError("read only")):
            with self.assertLogs(rag.logger, level="ERROR"):
                rag.write_retrieval_log({"search_query": "test"})

    def test_complexity_parser_accepts_punctuation_and_explanation(self):
        model = SimpleNamespace(
            invoke=lambda messages: SimpleNamespace(content="Simple. This asks one fact.")
        )
        with patch.object(rag, "llm", model):
            self.assertEqual(rag.complexity_check(state()), {"query_complexity": "simple"})

    def test_request_report_collects_events_and_resets_after_failure(self):
        def invoke(initial):
            rag.log_stage(initial, "query_generation", generated_queries=["Honda engine"])
            raise RuntimeError("model unavailable")
        with patch.object(rag, "rag_graph", SimpleNamespace(invoke=invoke)):
            with self.assertRaises(RuntimeError):
                rag.agentic_response("Compare engines")
        reports = list((self.log_directory / "requests").glob("*.json"))
        self.assertEqual(len(reports), 1)
        report = json.loads(reports[0].read_text())
        self.assertEqual(report["events"][0]["generated_queries"], ["Honda engine"])
        self.assertIn("model unavailable", report["error"])
        self.assertIsNone(rag._request_events.get())

    def test_request_report_links_search_and_context(self):
        def invoke(initial):
            docs = rag.retrieve_documents({**initial, "resolved_query": "engine"})
            return {**initial, **docs, "reranked_docs": docs["retrieved_docs"], "final_answer": "answer"}
        store = SimpleNamespace(similarity_search=lambda *args, **kwargs: [])
        with patch.object(rag, "rag_graph", SimpleNamespace(invoke=invoke)), patch.object(
            rag, "vector_store", store
        ), patch.object(rag, "catalog_similarity_search", return_value=["engine evidence"]):
            self.assertEqual(rag.agentic_response("engine"), "answer")
        report = json.loads(next((self.log_directory / "requests").glob("*.json")).read_text())
        self.assertEqual(report["stats"]["returned_chunks_including_repeats"], 1)
        search, selection = report["events"]
        self.assertEqual(search["catalog_chunks"][0]["chunk_id"], selection["selections"][0]["chunk_id"])
        self.assertEqual(report["final_context"], ["engine evidence"])

    def test_score_parser_accepts_json_surrounded_by_prose(self):
        content = "Here are the scores:\n```json\n{\"scores\":[10, 2.5, 0]}\n```"
        self.assertEqual(rag._parse_rerank_scores(content, 3), [10.0, 2.5, 0.0])

    def test_retrieval_interleaves_subqueries(self):
        class Store:
            def similarity_search(self, query, k):
                return [SimpleNamespace(page_content=f"{query}-{index}") for index in range(k)]

        with patch.object(rag, "vector_store", Store()):
            result = rag.retrieve_documents(state())

        self.assertEqual(
            result["retrieved_docs"][:4],
            ["Rudebox-0", "Robbie Williams-0", "Rudebox-1", "Robbie Williams-1"],
        )
        self.assertEqual(len(result["retrieved_docs"]), rag.MAX_RETRIEVED_DOCS)

    def test_retrieval_includes_catalog_evidence_with_source_label(self):
        class Store:
            def similarity_search(self, query, k):
                return [SimpleNamespace(page_content="legacy evidence")]

        with patch.object(rag, "vector_store", Store()), patch.object(
            rag,
            "catalog_similarity_search",
            return_value=["[Catalog source: 911.pdf, page 4]\nCatalog evidence"],
        ):
            result = rag.retrieve_documents(state(sub_queries=["Turbo S"]))

        self.assertEqual(
            result["retrieved_docs"][:2],
            ["legacy evidence", "[Catalog source: 911.pdf, page 4]\nCatalog evidence"],
        )

    def test_catalog_retrieval_survives_a_stopped_legacy_store(self):
        class BrokenStore:
            def similarity_search(self, query, k):
                raise ConnectionRefusedError("Qdrant is offline")

        catalog_passage = "[Catalog source: 911.pdf, page 4]\nCatalog evidence"
        with patch.object(rag, "vector_store", BrokenStore()), patch.object(
            rag, "catalog_similarity_search", return_value=[catalog_passage]
        ):
            result = rag.retrieve_documents(state(sub_queries=["Turbo S"]))

        self.assertEqual(result["retrieved_docs"], [catalog_passage])

    def test_bridge_retrieval_reserves_first_hop_evidence(self):
        class Store:
            def similarity_search(self, query, k):
                return [SimpleNamespace(page_content=f"new-{index}") for index in range(k)]

        first_hop = [f"first-hop-{index}" for index in range(rag.MAX_FIRST_HOP_DOCS)]
        with patch.object(rag, "vector_store", Store()):
            result = rag.retrieve_documents(
                state(
                    sub_queries=["follow-up"],
                    retrieved_docs=first_hop,
                    reranked_docs=first_hop,
                    bridge_expanded=True,
                )
            )

        self.assertEqual(result["retrieved_docs"][: rag.MAX_FIRST_HOP_DOCS], first_hop)
        self.assertEqual(len(result["retrieved_docs"]), rag.BRIDGE_RETRIEVED_DOCS)

    def test_retry_uses_larger_candidate_budget(self):
        class Store:
            def __init__(self):
                self.ks = []

            def similarity_search(self, query, k):
                self.ks.append(k)
                return [SimpleNamespace(page_content=f"{query}-{index}") for index in range(k)]

        store = Store()
        with patch.object(rag, "vector_store", store):
            result = rag.retrieve_documents(state(retry_count=1))

        self.assertTrue(all(k == rag.RETRY_RETRIEVED_DOCS for k in store.ks))
        self.assertEqual(len(result["retrieved_docs"]), rag.RETRY_RETRIEVED_DOCS)
        self.assertIn("Who recorded Rudebox?-11", result["retrieved_docs"])

    def test_bridge_expansion_uses_discovered_entity(self):
        class Model:
            def __init__(self):
                self.messages = None

            def invoke(self, messages):
                self.messages = messages
                return SimpleNamespace(content="Margaret Court current residence")

        model = Model()
        first_hop = [
            "1970 French Open\nJan Kodes and Margaret Court won the singles titles."
        ]
        with patch.object(rag, "llm", model):
            result = rag.expand_bridge_queries(
                state(
                    query_complexity="simple",
                    retrieved_docs=["dense-order distractor"],
                    reranked_docs=first_hop,
                )
            )

        self.assertEqual(
            result["sub_queries"],
            ["Who recorded Rudebox?", "Margaret Court current residence"],
        )
        self.assertTrue(result["bridge_expanded"])
        rendered_prompt = "\n".join(str(message.content) for message in model.messages)
        self.assertIn("Margaret Court", rendered_prompt)
        self.assertNotIn("dense-order distractor", rendered_prompt)

    def test_reranker_uses_one_model_call(self):
        class Model:
            def __init__(self):
                self.calls = 0

            def invoke(self, messages):
                self.calls += 1
                return SimpleNamespace(
                    content='{ "scores": [1, 10, 5, 2], "sufficient": true }'
                )

        model = Model()
        with patch.object(rag, "llm", model):
            result = rag.rerank_documents(
                state(retrieved_docs=["first", "best", "third", "fourth"])
            )

        self.assertEqual(model.calls, 1)
        self.assertEqual(result["reranked_docs"], ["best", "third", "fourth", "first"])
        self.assertEqual(result["top_score"], 10.0)
        self.assertTrue(result["evidence_sufficient"])

    def test_comparison_keeps_both_catalogs_despite_global_score_imbalance(self):
        porsche = [f"[Catalog source: Porsche.pdf, page {i}]\nV8 specifications {i}" for i in range(1, 6)]
        honda = "[Catalog source: Honda.pdf, page 1]\n1.5 litre turbocharged engine"
        model = SimpleNamespace(invoke=lambda messages: SimpleNamespace(
            content=json.dumps({"scores": [10, 10, 9, 9, 8, 7], "sufficient": True})))
        with patch.object(rag, "llm", model):
            result = rag.rerank_documents(state(
                retrieved_docs=[*porsche, honda],
                comparison_sources=[["Porsche.pdf"], ["Honda.pdf"]],
            ))
        self.assertIn(honda, result["reranked_docs"])
        self.assertIn(porsche[0], result["reranked_docs"])
        self.assertEqual(len(result["reranked_docs"]), 5)
        record = json.loads(next(self.log_directory.glob("*.json")).read_text())
        self.assertEqual(record["answer_context"], result["reranked_docs"])

    def test_missing_comparison_source_forces_more_retrieval(self):
        model = SimpleNamespace(invoke=lambda messages: SimpleNamespace(
            content='{"scores": [10], "sufficient": true}'))
        with patch.object(rag, "llm", model):
            result = rag.rerank_documents(state(
                retrieved_docs=["[Catalog source: Porsche.pdf, page 1]\nV8"],
                comparison_sources=[["Porsche.pdf"], ["Honda.pdf"]],
            ))
        self.assertFalse(result["evidence_sufficient"])

    def test_malformed_reranker_output_uses_dense_order(self):
        model = SimpleNamespace(invoke=lambda messages: SimpleNamespace(content="not scores"))
        with patch.object(rag, "llm", model):
            result = rag.rerank_documents(
                state(retrieved_docs=["first", "second", "third", "fourth"])
            )

        self.assertEqual(
            result["reranked_docs"], ["first", "second", "third", "fourth"]
        )
        self.assertEqual(result["top_score"], 0.0)
        self.assertFalse(result["evidence_sufficient"])
        record = json.loads(next(self.log_directory.glob("*.json")).read_text())
        self.assertEqual(record["score_origin"], "unscored_retrieval_order")
        self.assertIsNotNone(record["parse_error"])

    def test_simple_question_can_expand_based_on_missing_evidence(self):
        self.assertEqual(
            rag.route_after_rerank(
                state(query_complexity="simple", evidence_sufficient=False, missing_facts=["Artist residence"])
            ),
            "expand_bridge_queries",
        )

    def test_low_score_generates_after_retry(self):
        self.assertEqual(
            rag.route_after_rerank(
                state(
                    evidence_sufficient=False,
                    bridge_expanded=True,
                    retry_count=rag.MAX_RETRIES,
                )
            ),
            "generate_response",
        )

    def test_insufficient_without_specific_missing_facts_does_not_search(self):
        self.assertEqual(rag.route_after_rerank(state(evidence_sufficient=False)), "generate_response")

    def test_extra_score_is_repaired_once(self):
        responses = iter([
            '{"scores":[9,8,7],"sufficient":true}',
            '{"scores":[7,9],"sufficient":true,"missing_facts":[]}',
        ])
        call = Mock(side_effect=lambda messages: SimpleNamespace(content=next(responses)))
        with patch.object(rag, "llm", SimpleNamespace(invoke=call)):
            result = rag.rerank_documents(state(retrieved_docs=["first", "best"]))
        self.assertEqual(call.call_count, 2)
        self.assertEqual(result["reranked_docs"], ["best", "first"])
        self.assertEqual(result["top_score"], 9)
        log = json.loads(next(self.log_directory.glob("*.json")).read_text())
        self.assertEqual(log["score_origin"], "repaired_model")

    def test_failed_repair_preserves_previous_valid_ranking(self):
        model = SimpleNamespace(invoke=lambda messages: SimpleNamespace(content="malformed"))
        with patch.object(rag, "llm", model):
            result = rag.rerank_documents(state(
                retrieved_docs=["new distractor", "old best"],
                last_valid_docs=["old best"], last_valid_top_score=9,
                seen_chunk_ids=[rag.chunk_id("old best")],
            ))
        self.assertEqual(result["reranked_docs"], ["old best"])
        self.assertEqual(result["top_score"], 9)
        self.assertEqual(result["stop_reason"], "reranker_repair_failed")
        self.assertEqual(rag.route_after_rerank({**state(), **result}), "generate_response")

    def test_duplicate_evidence_skips_reranking_and_stops(self):
        call = Mock()
        with patch.object(rag, "llm", SimpleNamespace(invoke=call)):
            result = rag.rerank_documents(state(
                retrieved_docs=["known"], seen_chunk_ids=[rag.chunk_id("known")],
                last_valid_docs=["known"], missing_facts=["Honda torque"],
            ))
        call.assert_not_called()
        self.assertEqual(result["stop_reason"], "no_new_candidates")

    def test_new_but_irrelevant_evidence_stops_retry(self):
        model = SimpleNamespace(invoke=lambda messages: SimpleNamespace(content=
            '{"scores":[9,1],"sufficient":false,"missing_facts":["Honda torque"]}'))
        with patch.object(rag, "llm", model):
            result = rag.rerank_documents(state(
                retrieved_docs=["known", "irrelevant"],
                seen_chunk_ids=[rag.chunk_id("known")], last_valid_docs=["known"],
                bridge_expanded=True,
            ))
        self.assertEqual(result["stop_reason"], "no_useful_new_evidence")
        self.assertEqual(rag.route_after_rerank({**state(), **result}), "generate_response")

    def test_useful_new_evidence_and_specific_gap_allow_retry(self):
        model = SimpleNamespace(invoke=lambda messages: SimpleNamespace(content=
            '{"scores":[9,8],"sufficient":false,"missing_facts":["Honda torque"]}'))
        with patch.object(rag, "llm", model):
            result = rag.rerank_documents(state(
                retrieved_docs=["known", "new engine fact"],
                seen_chunk_ids=[rag.chunk_id("known")], bridge_expanded=True,
            ))
        self.assertEqual(result["stop_reason"], "")
        self.assertEqual(rag.route_after_rerank({**state(bridge_expanded=True), **result}), "increment_retry")

    def test_search_errors_are_not_hidden_as_empty_results(self):
        class BrokenStore:
            def similarity_search(self, query, k):
                raise RuntimeError("qdrant unavailable")

        with patch.object(rag, "vector_store", BrokenStore()):
            with self.assertRaisesRegex(RuntimeError, "qdrant unavailable"):
                rag.semantic_similarity_search("question")


if __name__ == "__main__":
    unittest.main()
