"""Offline tests for the instruction benchmark, with no model downloads."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check-instruct.py"
spec = importlib.util.spec_from_file_location("check_instruct", SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


class Tokenizer:
    chat_template = "local template"
    def __init__(self):
        self.calls = []
    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return [1, 2, 3]
    def encode(self, text, **kwargs):
        self.calls.append((text, kwargs))
        return [4, 5]


class InstructCheckTests(unittest.TestCase):
    def test_chat_template_and_plain_prompt(self):
        tok = Tokenizer()
        self.assertEqual(check.prompt_tokens(tok, "Hello", True), [1, 2, 3])
        self.assertEqual(tok.calls[-1][0], [{"role": "user", "content": "Hello"}])
        self.assertFalse(tok.calls[-1][1]["enable_thinking"])
        self.assertTrue(tok.calls[-1][1]["add_generation_prompt"])
        self.assertEqual(check.prompt_tokens(tok, "Hello", False), [4, 5])
        self.assertFalse(tok.calls[-1][1]["truncation"])
        tok.chat_template = None
        with self.assertRaisesRegex(ValueError, "no chat template"):
            check.prompt_tokens(tok, "Hello", True)

    def test_qwen2_fixed_chatml_and_delimiter_validation(self):
        class QwenTokenizer:
            def get_vocab(self):
                return {"<|im_start|>": 151644, "<|im_end|>": 151645}
            def convert_tokens_to_ids(self, token):
                return self.get_vocab()[token]
            def encode(self, text, **kwargs):
                self.assert_options = kwargs
                return [len(text)]
        tok = QwenTokenizer()
        result = check.prompt_tokens(tok, "Hello", True, "qwen2")
        self.assertEqual(result, [151644, len("system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant."), 151645,
                                  1, 151644, len("user\nHello"), 151645, 1,
                                  151644, len("assistant\n")])
        self.assertFalse(tok.assert_options["add_special_tokens"])
        tok.get_vocab = lambda: {}
        with self.assertRaisesRegex(ValueError, "requires.*token ID"):
            check.prompt_tokens(tok, "Hello", True, "qwen2")

    def test_context_is_never_truncated(self):
        check.check_context([1, 2], 4, 2, "test")
        with self.assertRaisesRegex(ValueError, "2 prompt tokens.*exceed context"):
            check.check_context([1, 2], 3, 2, "test")
        with self.assertRaisesRegex(ValueError, "empty prompt"):
            check.check_context([], 5, 2, "test")

    def test_task_scores(self):
        self.assertTrue(check.score('{"city":"Paris", "name":"Ada"}', {"name": "Ada", "city": "Paris"}))
        self.assertFalse(check.score('Answer: {"name":"Ada", "city":"Paris"}', {"name": "Ada", "city": "Paris"}))
        self.assertFalse(check.score('{"name":"Ada", "city":"Paris", "extra":1}', {"name": "Ada", "city": "Paris"}))
        self.assertTrue(check.score(" Paris.\n", "Paris"))
        self.assertFalse(check.score("Paris, France", "Paris"))

    def test_generation_timing_eos_and_sequence(self):
        seen = []
        values = iter([5, 9, 3])
        ticks = iter([10.0, 11.0, 13.0])
        def step(seq):
            seen.append(list(seq))
            return next(values)
        result = check.generate(step, [1, 2], 3, {9}, clock=lambda: next(ticks))
        self.assertEqual(seen, [[1, 2], [1, 2, 5]])
        self.assertEqual(result["tokens"], [5, 9])
        self.assertEqual(result["stop"], "eos")
        self.assertEqual(result["prefill_first_token_seconds"], 1.0)
        self.assertEqual(result["decode_seconds"], 2.0)

    def test_exact_parity_requires_all_cases_even_when_source_answers_wrong(self):
        rows = [dict(case=case["id"], backend=backend, token_exact_match=True, task_pass=False)
                for case in check.CASES for backend in ("source_cpu", "coreml_original", "coreml_kv")]
        self.assertTrue(check.exact_parity(rows))
        self.assertFalse(check.exact_parity(rows[:-1]))
        rows[-1]["token_exact_match"] = False
        self.assertFalse(check.exact_parity(rows))

    def test_package_must_be_local(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "Model.mlpackage").mkdir()
            self.assertEqual(check.package_path(folder, "Model.mlpackage"), (folder / "Model.mlpackage").resolve())
            (folder / "bad.txt").touch()
            with self.assertRaisesRegex(ValueError, "Invalid"):
                check.package_path(folder, "bad.txt")


if __name__ == "__main__":
    unittest.main()
