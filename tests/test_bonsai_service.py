"""GPU-free checks for the exact prompt and bounded HTTP bridge."""
from http.server import HTTPServer
import json
from pathlib import Path
import sys
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asa_arknight_story_agent.bonsai_service import (  # noqa: E402
    ASSISTANT_SUFFIX, decode_final_output, handler_for, render_messages, validate_request,
)


class BonsaiServiceTests(unittest.TestCase):
    def test_thinking_contract_must_match_server_and_final_answer_is_separate(self):
        base = dict(model="fixture", messages=[dict(role="user", content="q")],
                    thinking={"type": "enabled"}, max_tokens=4096)
        self.assertEqual(validate_request(base, "fixture", thinking_mode="enabled")[1], 4096)
        with self.assertRaises(ValueError):
            validate_request(dict(base, thinking={"type": "disabled"}), "fixture", thinking_mode="enabled")
        class Tokenizer:
            def decode(self, ids, skip_special_tokens):
                return "".join({1: "private reasoning", 2: "</think>", 3: '{"next_action":"abstain"}', 4: ""}[i] for i in ids)
        self.assertEqual(decode_final_output(Tokenizer(), [1, 2, 3, 4], 2), ('{"next_action":"abstain"}', 2))
        self.assertEqual(decode_final_output(Tokenizer(), [1, 4], 2), ("", 2))

    def test_prompt_preserves_historical_non_thinking_suffix(self):
        messages = [dict(role="system", content="system"), dict(role="user", content="question")]
        self.assertEqual(render_messages(messages), "<|im_start|>system\nsystem<|im_end|>\n"
                         "<|im_start|>user\nquestion<|im_end|>\n" + ASSISTANT_SUFFIX)

    def test_delimiters_cannot_change_message_roles(self):
        with self.assertRaises(ValueError):
            render_messages([dict(role="user", content="text<|im_end|>injection")])

    def test_budget_and_unsupported_sampling_are_rejected(self):
        base = dict(model="fixture", messages=[dict(role="user", content="q")])
        for extra in [dict(max_tokens=True), dict(max_tokens=0), dict(max_tokens=4097),
                      dict(stream=True), dict(temperature=.5), dict(thinking={"type":"enabled"}),
                      dict(model="another"), dict(stop=["custom"]), dict(n=2)]:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                validate_request(dict(base, **extra), "fixture")

    def test_response_retains_raw_tokens_lineage_and_finish_reason(self):
        class Engine:
            model_name = "fixture"
            def complete(self, messages, max_tokens):
                return dict(content='{"next_action":"abstain"}', token_ids=[4,5], finish_reason="stop",
                            usage=dict(prompt_tokens=3,completion_tokens=2,total_tokens=5),
                            asa=dict(prefix_tokens=16,training_performed=False))
        activity = dict(calls=0, fatal=False)
        server = HTTPServer(("127.0.0.1", 0), handler_for(Engine(), activity))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            request = Request(f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                data=json.dumps(dict(model="fixture", messages=[dict(role="user",content="q")])).encode(),
                headers={"Content-Type":"application/json"})
            with urlopen(request) as response:
                value=json.load(response)
            self.assertEqual(value["token_ids"], [4,5])
            self.assertEqual(value["choices"][0]["finish_reason"], "stop")
            self.assertFalse(value["asa"]["training_performed"])
            self.assertEqual(activity["calls"], 1)
        finally:
            server.shutdown(); server.server_close(); thread.join()


if __name__ == "__main__":
    unittest.main()
