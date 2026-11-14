"""Contract tests for evidence identity, review and adaptive retrieval."""
import copy
from http.server import ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import sys
import threading
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asa_arknight_story_agent.narrative_agent import (  # noqa: E402
    DecisionError, Evidence, EvidenceError, NarrativeAgent,
)


def decision(action="answer", *, quote="Alice spoke to Bob.", eid="E1"):
    return dict(premise_status="supported" if action == "answer" else "not_established",
                action=action, premise_summary="Evidence-level assessment", message="Evidence is missing.",
                missing_information=[] if action == "answer" else ["speaker"],
                retrieval_queries=["speaker"] if action == "retrieve" else [],
                claims=[dict(text="Alice spoke to Bob.", subject="Alice", relation="spoke to",
                             object="Bob", time_scope="scene", evidence=[dict(evidence_id=eid, quote=quote)])]
                if action == "answer" else [])


class ScriptedModel:
    def __init__(self, *outputs):
        self.outputs = iter(copy.deepcopy(outputs))
        self.messages = []

    def complete(self, messages):
        self.messages.append(copy.deepcopy(messages))
        return next(self.outputs)


class NarrativeAgentTests(unittest.TestCase):
    def test_only_reviewed_claims_reach_answer(self):
        draft = decision()
        draft["claims"][0]["text"] = "Bob spoke to Alice."
        result = NarrativeAgent(ScriptedModel(draft, decision())).ask(
            "Who spoke?", [Evidence("scene-1", "Alice spoke to Bob.")])
        self.assertEqual(result["answer"], "Alice spoke to Bob. [E1]")
        self.assertEqual([t["stage"] for t in result["trace"]], ["assess", "review"])

    def test_false_premise_does_not_create_answer_claims(self):
        model = ScriptedModel(decision("abstain"), decision("abstain"))
        result = NarrativeAgent(model).ask("Who left?", [Evidence("1", "Alice spoke to Bob.")])
        self.assertEqual(result["action"], "abstain")
        self.assertEqual(result["claims"], [])

    def test_reviewer_can_request_more_evidence_and_stable_ids_survive(self):
        model = ScriptedModel(decision(), decision("retrieve"), decision(eid="E2"), decision(eid="E2"))
        queries = []
        def search(query, top_k):
            queries.append(query)
            return [Evidence("new", "Alice spoke to Bob.")]
        result = NarrativeAgent(model, search, max_retrieval_rounds=1).ask(
            "Who spoke?", [Evidence("old", "The first scene.")])
        self.assertEqual(queries, ["speaker"])
        self.assertEqual(result["claims"][0]["evidence"][0]["evidence_id"], "E2")
        self.assertEqual(result["retrieval_rounds"], 1)

    def test_invalid_quotes_are_repaired_not_silently_dropped(self):
        model = ScriptedModel(decision(quote="fabricated quotation"), decision(), decision())
        result = NarrativeAgent(model).ask("Who spoke?", [Evidence("1", "Alice spoke to Bob.")])
        self.assertEqual(result["action"], "answer")
        self.assertEqual(result["trace"][0]["stage"], "invalid_output")

    def test_two_invalid_quotes_raise_instead_of_becoming_abstention(self):
        bad = decision(quote="fabricated quotation")
        with self.assertRaises(DecisionError):
            NarrativeAgent(ScriptedModel(bad, bad)).ask("Q", [Evidence("1", "original")])

    def test_exhausted_retrieval_budget_is_explicit_in_prompt(self):
        model = ScriptedModel(decision("retrieve"), decision("abstain"), decision("abstain"))
        result = NarrativeAgent(model, lambda q, k: [], max_retrieval_rounds=0).ask("Q", [])
        self.assertEqual(result["action"], "abstain")
        self.assertIn('"retrieval_available": false', model.messages[0][1]["content"])

    def test_evidence_is_not_truncated_to_fit(self):
        with self.assertRaises(EvidenceError):
            NarrativeAgent(ScriptedModel(), max_evidence_chars=2).ask("Q", [Evidence("1", "long")])

    def test_conflicting_versions_of_same_document_are_not_merged(self):
        with self.assertRaises(EvidenceError):
            NarrativeAgent(ScriptedModel()).ask("Q", [Evidence("1", "a"), Evidence("1", "b")])

    def test_unknown_evidence_id_is_rejected(self):
        with self.assertRaises(DecisionError):
            NarrativeAgent(ScriptedModel(decision(eid="E99"), decision(eid="E99"))).ask(
                "Q", [Evidence("1", "Alice spoke to Bob.")])

    def test_model_must_resolve_its_own_premise_action_contradiction(self):
        inconsistent = decision()
        inconsistent["premise_status"] = "not_established"
        model = ScriptedModel(inconsistent, decision("abstain"), decision("abstain"))
        result = NarrativeAgent(model).ask("Q", [Evidence("1", "Alice spoke to Bob.")])
        self.assertEqual(result["action"], "abstain")
        self.assertIn("own assessment", result["trace"][0]["error"])

    def test_premise_consistency_repair_can_correct_assessment_and_still_answer(self):
        inconsistent = decision()
        inconsistent["premise_status"] = "not_established"
        model = ScriptedModel(inconsistent, decision(), decision())
        result = NarrativeAgent(model).ask("Q", [Evidence("1", "Alice spoke to Bob.")])
        self.assertEqual(result["action"], "answer")

    def test_http_api_and_frontend_use_the_same_agent(self):
        script = Path(__file__).resolve().parents[1] / "scripts/run_narrative_agent.py"
        spec = importlib.util.spec_from_file_location("narrative_server", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model = ScriptedModel(decision(), decision())
        agent = NarrativeAgent(model, lambda q, k: [Evidence("scene-1", "Alice spoke to Bob.")])
        server = ThreadingHTTPServer(("127.0.0.1", 0), module.handler_for(agent, "fixture"))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(base + "/health") as response:
                self.assertEqual(json.load(response)["status"], "ready")
            with urlopen(base) as response:
                self.assertIn("剧情问答", response.read().decode())
            request = Request(base + "/api/ask", data=json.dumps({"question": "Who spoke?"}).encode(),
                              headers={"Content-Type": "application/json"})
            with urlopen(request) as response:
                self.assertEqual(json.load(response)["answer"], "Alice spoke to Bob. [E1]")
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_model_contract_failure_is_service_error_not_bad_user_request(self):
        script = Path(__file__).resolve().parents[1] / "scripts/run_narrative_agent.py"
        spec = importlib.util.spec_from_file_location("narrative_error_server", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        class BadAgent:
            def ask(self, *args, **kwargs):
                raise DecisionError("private invalid quote")
        server = ThreadingHTTPServer(("127.0.0.1", 0), module.handler_for(BadAgent(), "fixture"))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            request = Request(f"http://127.0.0.1:{server.server_port}/api/ask",
                data=b'{"question":"Q"}', headers={"Content-Type": "application/json"})
            with self.assertRaises(HTTPError) as caught:
                urlopen(request)
            self.assertEqual(caught.exception.code, 502)
            self.assertNotIn("private invalid quote", caught.exception.read().decode())
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
