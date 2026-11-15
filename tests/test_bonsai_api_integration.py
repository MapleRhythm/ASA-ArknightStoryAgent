"""Compatibility checks for serving the original reader through the existing API runner."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
spec=importlib.util.spec_from_file_location('bonsai_api_runner',ROOT/'api-mode/run_api_inference.py')
api=importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)
from asa_arknight_story_agent.bonsai_service import render_messages

PROMPT=('<|im_start|>system\nsystem text \n<|im_end|>\n'
        '<|im_start|>user\noutput_schema: grounded_action_exx_v1\nquestion \n<|im_end|>\n'
        '<|im_start|>assistant\n<think>\n\n</think>\n\n')


class BonsaiAPIIntegrationTests(unittest.TestCase):
    def make_runner(self, **options):
        runner=api.OpenAICompatibleAPIRunner(api_base_url='http://127.0.0.1:18766/v1',
            api_key=None,api_key_env='LOCAL_KEY',model='asa-bonsai2-input-1117',
            max_tokens=1024,temperature=0,**options)
        runner._write_request_log=lambda **kwargs:None
        runner._post_chat_completion=lambda payload:self.capture(payload)
        return runner

    def capture(self,payload):
        self.payload=payload
        return {'choices':[{'message':{'content':'{"next_action":"abstain","reason":"unknown"}'}}]}

    def test_default_remote_floor_and_appendix_remain(self):
        runner=self.make_runner()
        runner.generate(PROMPT,max_tokens=256)
        self.assertEqual(self.payload['max_tokens'],4096)
        self.assertIn(api.API_MODE_SYSTEM_APPENDIX,self.payload['messages'][0]['content'])

    def test_local_runner_preserves_exact_prompt_and_explicit_budget(self):
        runner=self.make_runner(json_min_tokens=0,append_api_instructions=False)
        runner.generate(PROMPT,max_tokens=256)
        self.assertEqual(self.payload['max_tokens'],256)
        self.assertEqual(render_messages(self.payload['messages']),PROMPT)
        self.assertEqual(runner.describe_runtime()['adapter_state'],'server_managed_not_inferred')

    def test_credentials_still_required_by_default_but_optional_when_explicit(self):
        with self.assertRaises(SystemExit):api.require_or_validate_api_key(None,'LOCAL_KEY')
        api.require_or_validate_api_key(None,'LOCAL_KEY',required=False)

    def test_local_preset_disables_graph_and_implicit_prompt_mutation(self):
        preset=json.loads((ROOT/'configs/runtime_cpu_api_bonsai27b_reader.json').read_text())
        self.assertFalse(preset['retrieval']['enable_minirag'])
        self.assertFalse(preset['generator']['append_api_instructions'])
        self.assertFalse(preset['generator']['require_api_key'])
        self.assertEqual(preset['generator']['json_min_tokens'],0)

    def test_responses_runner_honors_the_same_explicit_local_budget(self):
        runner=api.ResponsesAPIRunner(api_base_url='http://127.0.0.1:9000/v1',api_key=None,
            api_key_env='LOCAL_KEY',model='fixture',max_tokens=1024,json_min_tokens=0,
            append_api_instructions=False)
        def post(payload):
            self.payload=payload
            return {'output_text':'{}'}
        runner._post_chat_completion=post
        self.assertEqual(runner.generate(PROMPT,max_tokens=128),'{}')
        self.assertEqual(self.payload['max_output_tokens'],128)
        self.assertEqual(self.payload['input'][0]['content'][0]['text'],'system text \n')


if __name__=='__main__':unittest.main()
