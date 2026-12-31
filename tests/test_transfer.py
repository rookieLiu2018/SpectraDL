"""Offline regression tests for the public TSL corpus and Phase 3."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PHASE1 = ROOT / "1_test_specification_extraction"
SPECS = PHASE1 / "operator_test_specifications"
sys.path.insert(0, str(ROOT / "3_Test_Case_Generation&Execution"))

import bug_pattern_transfer as transfer
from spectradl.retrieval import calculate_structural_similarity, extract_param_info, parse_tsl_structured
from spectradl.schemas import FaultCompositeFrame, TestOracle


def spec(name):
    return SPECS / f"{name}_TSL.json"


def manager(name):
    return transfer.MigrationManager(spec(name).read_text(encoding="utf-8"))


def first_choices(model):
    return {category.name: category.choices[0].name for category in model.categories}


class CorpusTests(unittest.TestCase):
    def test_all_retrieval_ids_resolve_to_distinct_validator_categories(self):
        names = {op["operator_name"] for op in json.loads(
            (PHASE1 / "aligned_documentation.json").read_text(encoding="utf-8")
        )}
        self.assertEqual(names, {p.name.removesuffix("_TSL.json") for p in SPECS.glob("*_TSL.json")})
        for name in sorted(names):
            with self.subTest(operator=name):
                data = parse_tsl_structured(spec(name))
                self.assertEqual(data["name"], name)
                model = manager(name)
                ids = extract_param_info(data)
                self.assertCountEqual([transfer._category_key(x["id"]) for x in ids], model.labels)
                self.assertIn("Framework", model.cat_map)
                self.assertIn("Device", model.cat_map)

    def test_complex_choices_require_the_corresponding_dtype(self):
        for op, prefix, overrides in [
            ("count_nonzero", "Input", {}),
            ("nanmean", "Input", {}),
            ("scatter", "Updates", {"Indices shape": "1-D tensor", "Indices dtype": "complex64"}),
            ("split", "tensor", {"tensor shape": "1-D tensor"}),
            ("squeeze", "input", {}),
            ("tile", "Input", {}),
            ("trace", "input", {"input shape": "rank = 2"}),
        ]:
            with self.subTest(operator=op):
                model = manager(op)
                frame = {**first_choices(model), **overrides}
                frame[prefix + " value"] = "complex numbers" if op == "split" else "finite complex numbers"
                frame[prefix + " dtype"] = "complex64"
                self.assertTrue(model.validator.validate_frame(frame)[0])
                frame[prefix + " dtype"] = "float32"
                ok, reason = model.validator.validate_frame(frame)
                self.assertFalse(ok)
                self.assertIn(prefix + " value", reason)

    def test_parameter_guards_do_not_leak_between_arguments(self):
        for op, valid, change in [
            ("clamp", {"max shape": "tensor broadcastable to input shape"}, {"max type": "int"}),
            ("clamp", {"min shape": "tensor broadcastable to input shape"}, {"min type": "float"}),
            ("adaptive_avg_pool3d", {"output_size type": "tuple", "output_size shape": "3 elements",
                                     "output_size value": "None"}, {"output_size type": "int"}),
            ("max_pool2d", {"Input dtype": "float32"}, {"padding type": "string"}),
            ("max_pool2d", {"Framework": "tensorflow", "Input dtype": "float32",
                            "padding type": "string", "padding shape": "enum string",
                            "padding value": "'SAME'"}, {"padding value": ">= 0"}),
            ("diagonal", {"Framework": "tensorflow", "input shape": "2-D tensor", "off type": "tuple of two ints",
                          "off shape": "tuple of length 2",
                          "off value": "two-element tuple of ints with offset[0] <= offset[1]"},
                         {"off value": "two-element tuple of ints with offset[0] > offset[1]"}),
        ]:
            with self.subTest(operator=op, changed=change):
                model = manager(op)
                frame = {**first_choices(model), **valid}
                ok, message = model.validator.validate_frame(frame)
                self.assertTrue(ok, message)
                self.assertFalse(model.validator.validate_frame({**frame, **change}, strict_schema=True)[0])

    def test_fold_distinguishes_the_five_sequence_guards(self):
        model = manager("fold")
        for arg in ("output_size", "kernel_size", "dilation", "padding", "stride"):
            with self.subTest(arg=arg):
                frame = first_choices(model)
                frame[arg + " type"] = "list[int]"
                frame[arg + " shape"] = "list of two ints"
                self.assertTrue(model.validator.validate_frame(frame)[0])
                frame[arg + " value"] = "element count != 2"
                self.assertIn("[error]", model.validator.validate_frame(frame)[1])
                frame[arg + " type"] = "int"
                self.assertIn("condition", model.validator.validate_frame(frame)[1])


    def test_punctuation_and_framework_guards(self):
        for op in ("det", "le", "rfft2"):
            with self.subTest(op=op):
                model = manager(op)
                choices = [c.name for cat in model.categories for c in cat.choices]
                self.assertIn("float32", choices)
                self.assertIn("Inf", choices)
                self.assertFalse(any("[if " in c or c.endswith(".") for c in choices))
        for op, changes in (
            ("fractional_max_pool2d", {"Framework": "tensorflow", "input dtype": "float16"}),
            ("pixel_shuffle", {"Framework": "tensorflow", "Input dtype": "float32",
                               "upscale_factor value": "≥1"}),
            ("permute", {"Framework": "torch", "Dims type": "list of int"}),
        ):
            with self.subTest(op=op):
                model = manager(op)
                frame = {**first_choices(model), **changes}
                self.assertFalse(model.validator.validate_frame(frame, strict_schema=True)[0])

    def test_only_framework_category_defines_the_framework(self):
        for path in SPECS.glob("*_TSL.json"):
            model = manager(path.name.removesuffix("_TSL.json"))
            for category in model.categories:
                if category.name == "Framework":
                    continue
                for choice in category.choices:
                    props = choice.props + choice.if_props + choice.else_props
                    for prop in props:
                        self.assertNotIn(prop.name, {"Torch", "TF", "MS", "Paddle"}, path.name)
                        self.assertNotIn("||", prop.name, path.name)


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.src = {"Framework": "torch", "Device": "CPU", "Input dtype": "float32",
                    "Input shape": "1-D tensor", "Input value": "finite real within [−1, 1]"}
        self.fcf = FaultCompositeFrame("asin", [self.src, {**self.src, "Device": "GPU"}],
                                       TestOracle("Compare devices", "Equal outputs"))
        _, self.alignment = calculate_structural_similarity(
            parse_tsl_structured(spec("asin")), parse_tsl_structured(spec("sigmoid"))
        )

    def test_full_ids_and_target_spelling(self):
        source = {k.lower(): v for k, v in reversed(list(self.src.items()))}
        model = manager("sigmoid")
        expected = {**self.src, "Input value": "any finite real number"}
        self.assertEqual(model.construct_scf_structural(source, self.alignment), expected)
        renamed = transfer.MigrationManager("Other input shape:\n  1-D tensor.\nAxis:\n  int.")
        self.assertEqual(renamed.construct_scf_structural(
            {"Input shape": "1-D tensor", "dim": "int"},
            {"param:input.shape": "param:other.input shape", "param:dim.options": "param:axis.options"}
        ), {"Other input shape": "1-D tensor", "Axis": "int"})

    def test_decimal_values_and_indexed_choices_keep_their_full_label(self):
        model = transfer.MigrationManager("X value:\n  within [0.1, 0.9].\n  list[int]. [error]")
        self.assertTrue(model.validator.validate_frame({"X value": "within [0.1, 0.9]"})[0])
        self.assertIn("[error]", model.validator.validate_frame({"X value": "list[int]"})[1])
        self.assertFalse(model.validator.validate_frame({"X value": "within [0"})[0])

    def test_incomplete_or_unmappable_frame_drops_the_whole_relation(self):
        for bad in [{"Device": "unsupported"}, {"Input dtype": None}]:
            with self.subTest(change=bad), contextlib.redirect_stderr(io.StringIO()) as log:
                self.fcf.test_frames[1] = {**self.src, **bad}
                self.assertIsNone(transfer.generalize_structurally(self.fcf, "sigmoid", SPECS, self.alignment))
                self.assertIn("sigmoid", log.getvalue())

    def test_later_frame_violation_changes_oracle(self):
        self.fcf.test_frames[1]["Input shape"] = "incompatible shape"
        scf = transfer.generalize_structurally(self.fcf, "sigmoid", SPECS, self.alignment)
        self.assertEqual(scf.test_oracle.status, "expected_error")
        self.assertIn("Frame 2", scf.test_oracle.violation_info)
        self.assertEqual(self.fcf.test_oracle.status, "valid")
        with self.assertRaises(ValueError):
            manager("sigmoid").build_scf(self.fcf, "sigmoid", scf.test_frames[:1], "semantic")
        del scf.test_frames[1]["Input value"]
        with self.assertRaises(ValueError):
            manager("sigmoid").build_scf(self.fcf, "sigmoid", scf.test_frames, "semantic")

    def test_semantic_transfer_reports_both_frame_orders(self):
        valid = {**self.src, "Input value": "any finite real number"}
        invalid = {**valid, "Device": "GPU", "Input shape": "incompatible shape"}
        client = Mock()
        response = client.return_value.chat.completions.create.return_value
        with patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=client)}), \
                contextlib.redirect_stdout(io.StringIO()):
            for frames in ([valid, invalid], [invalid, valid]):
                self.fcf.test_frames = [{**self.src, "Device": f["Device"]} for f in frames]
                response.choices = [SimpleNamespace(message=SimpleNamespace(content=json.dumps(frames)))]
                scf = transfer.generalize_semantically_llm(self.fcf, "sigmoid", SPECS, "dummy", "dummy")
                self.assertEqual(scf.test_oracle.status, "expected_error")
                checks = scf.metadata["target_frame_validation"]
                self.assertEqual([x["valid"] for x in checks], [f == valid for f in frames])
                self.assertIn(f"Frame {frames.index(invalid) + 1}", scf.test_oracle.violation_info)

    def test_invalid_spec_fails_before_any_model_call(self):
        for invalid in ("", "X:\n  a.\nY:", "X:\n  a. [if Missing]", "X:\n  a. [if Broken", "X:\n  a. [typo]"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                transfer.MigrationManager(invalid)
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stderr(io.StringIO()) as log:
            (Path(work) / "bad_TSL.json").write_text("X:\n  a. [if Missing]", encoding="utf-8")
            client = Mock()
            with patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=client)}), contextlib.redirect_stdout(io.StringIO()):
                self.assertIsNone(transfer.generalize_structurally(self.fcf, "bad", work, self.alignment))
                self.assertIsNone(transfer.generalize_semantically_llm(self.fcf, "bad", work, "dummy", "dummy"))
            client.assert_not_called()
            self.assertIn("Missing", log.getvalue())

    def test_no_silent_field_loss_or_opposite_value(self):
        with self.assertRaisesRegex(ValueError, "Unmapped source"):
            manager("sigmoid").construct_scf_structural({**self.src, "Extra": "x"}, self.alignment)
        projected = manager("log2")._project_value("finite real < 0", "Input value")
        self.assertEqual(projected, "finite real ≤ 0")
        self.assertIsNone(manager("ifft")._project_value("finite real within [−1, 1]", "input value"))
        self.assertIsNone(manager("sigmoid")._project_value("scalar", "Input shape"))
        self.assertIsNone(manager("abs")._project_value("Inf", "Input value"))
        self.assertEqual(manager("abs")._project_value("-Inf", "Input value"), "-Inf")

    def test_exact_complex_vector_and_auditable_projection(self):
        for frame in self.fcf.test_frames:
            frame.update({"Input dtype": "complex128", "Input value": "Inf"})
        api = {"sigmoid": dict.fromkeys(["torch", "paddle", "tf", "mindspore"])}
        results = transfer.transfer_variants(self.fcf, "sigmoid", SPECS, "structural",
                                             api_mapping=api, alignment=self.alignment)
        self.assertEqual(results["torch"].test_frames, self.fcf.test_frames)
        self.assertNotIn("projected_choices", results["torch"].metadata)
        for frame in self.fcf.test_frames:
            frame["Input value"] = "complex numbers containing Inf or NaN"
        results = transfer.transfer_variants(self.fcf, "sigmoid", SPECS, "structural",
                                             api_mapping=api, alignment=self.alignment)
        changes = results["paddle"].metadata["projected_choices"]
        self.assertEqual([change["frame"] for change in changes], [1, 2])
        self.assertEqual(changes[0]["target_choice"], "complex number containing both Inf and NaN")

    def test_per_framework_validation_uses_original_oracle(self):
        # The source framework rejects this choice. Other variants must be
        # revalidated, not inherit the first framework's rejection.
        self.fcf.operator_name = "log"
        for frame in self.fcf.test_frames:
            frame.update({"Framework": "mindspore", "Input value": "finite real < 0"})
        outputs = transfer.transfer_variants(
            self.fcf, "log", SPECS, "source",
            api_mapping={"log": dict.fromkeys(["torch", "tf", "paddle", "mindspore"])},
        )
        self.assertEqual(outputs["mindspore"].test_oracle.status, "expected_error")
        for key in ["torch", "tf", "paddle"]:
            self.assertEqual(outputs[key].test_oracle.status, "valid")
            self.assertEqual(outputs[key].test_oracle.expected_behavior, "Equal outputs")
        self.assertEqual(self.fcf.test_frames[0]["Framework"], "mindspore")

    def test_framework_intersection_and_missing_source_framework_on_target(self):
        for frame in self.fcf.test_frames:
            frame.update({"Framework": "mindspore", "Input value": "Inf"})
        _, alignment = calculate_structural_similarity(
            parse_tsl_structured(spec("asin")), parse_tsl_structured(spec("fft2"))
        )
        with contextlib.redirect_stderr(io.StringIO()) as log:
            variants = transfer.transfer_variants(
                self.fcf, "fft2", SPECS, "structural", alignment=alignment,
                api_mapping={"fft2": {"torch": "torch.fft.fft2", "mindspore": "unused"}},
            )
        self.assertEqual(list(variants), ["torch"])
        self.assertIn("mindspore", log.getvalue())
        self.assertEqual([f["Framework"] for f in variants["torch"].test_frames], ["torch"] * 2)

    def test_one_semantic_call_expands_all_frameworks_without_swapping_devices(self):
        frames = [{**frame, "Input value": "any finite real number"} for frame in self.fcf.test_frames]
        api_map = {"sigmoid": dict.fromkeys(["torch", "tf", "mindspore", "paddle"])}
        with patch.object(transfer, "_semantic_frames", return_value=frames) as mock:
            outputs = transfer.transfer_variants(self.fcf, "sigmoid", SPECS, "semantic", api_mapping=api_map)
            mock.assert_called_once()
            self.assertEqual(set(outputs), set(api_map["sigmoid"]))
            mock.return_value = frames[::-1]
            with self.assertRaisesRegex(ValueError, "Device"):
                transfer.transfer_variants(self.fcf, "sigmoid", SPECS, "semantic", api_mapping=api_map)

    def test_code_generation_uses_framework_reference_and_temperature(self):
        stubs = {
            "openai": SimpleNamespace(OpenAI=Mock()),
            "tqdm": SimpleNamespace(tqdm=lambda items, **kwargs: items),
        }
        with patch.dict(sys.modules, stubs):
            import generate_tests

            client = Mock()
            request = client.chat.completions.create
            request.return_value.choices = [SimpleNamespace(message=SimpleNamespace(content="pass"))]
            prompt = generate_tests.build_code_gen_prompt(
                self.fcf.to_dict(), "torch.asin",
                {"doc": "asin(input, *, out=None)", "examples": "torch.asin(x)"},
            )
            self.assertIn("asin(input, *, out=None)", prompt)
            self.assertIn("torch.asin(x)", prompt)
            self.assertEqual(generate_tests.call_llm_for_code_gen(client, "test", prompt), "pass")
            self.assertEqual(request.call_args.kwargs["temperature"], 0.3)
            generate_tests.call_llm_for_code_gen(client, "test", prompt, None)
            self.assertNotIn("temperature", request.call_args.kwargs)

    def test_cli_transfer_to_generator_offline(self):
        encoder = Mock()
        encoder.encode.side_effect = lambda docs, **kwargs: np.zeros((len(docs), 1))
        stubs = {
            "sentence_transformers": SimpleNamespace(SentenceTransformer=lambda *args: encoder),
            "openai": SimpleNamespace(OpenAI=Mock()),
            "tqdm": SimpleNamespace(tqdm=lambda items, **kwargs: items),
        }
        with tempfile.TemporaryDirectory() as work, patch.dict(sys.modules, stubs), \
                contextlib.redirect_stdout(io.StringIO()):
            import generate_tests

            for frame in self.fcf.test_frames:
                frame["Input value"] = "Inf"
            source = Path(work) / "pattern_demo.json"
            source.write_text(json.dumps(self.fcf.to_dict()), encoding="utf-8")
            scfs, output = Path(work) / "scfs", Path(work) / "output"
            with patch.dict(os.environ, {"OPENAI_API_KEY": ""}), patch.object(
                sys, "argv", ["transfer", "--source_fcf", str(source),
                              "--tsl_dir", str(SPECS), "--output_dir", str(scfs)]
            ), contextlib.redirect_stderr(io.StringIO()) as diagnostics:
                transfer.main()
            for skipped in ("ifft", "abs", "sign"):
                self.assertIn(f"transfer to {skipped}:", diagnostics.getvalue())
            paths = list(scfs.glob("*.json"))
            self.assertEqual(len(paths), 203)
            groups = {}
            for path in paths:
                data = json.loads(path.read_text(encoding="utf-8"))
                frames = data["test_frames"]
                self.assertEqual([frame["Device"] for frame in frames], ["CPU", "GPU"])
                self.assertEqual(len({f["Framework"] for f in frames}), 1)
                op = data["operator_name"]
                fw = transfer.normalise_framework_key(frames[0]["Framework"])
                self.assertTrue(path.stem.endswith(f"_{op}_{fw}"))
                self.assertNotIn(fw, groups.setdefault(op, {}))
                groups[op][fw] = data
            for op in ("asin", "sigmoid"):
                self.assertEqual(set(groups[op]), {"torch", "tf", "paddle", "mindspore"})
                for data in groups[op].values():
                    self.assertEqual(data["transfer_mode"], "source" if op == "asin" else "structural")
                    self.assertEqual(data["test_oracle"]["status"], "valid")
                    for frame, ref in zip(data["test_frames"], self.fcf.test_frames):
                        self.assertEqual({**frame, "Framework": "torch"}, ref)
            self.assertEqual(groups["angle"]["mindspore"]["test_oracle"]["status"], "expected_error")
            self.assertEqual(groups["angle"]["torch"]["test_oracle"]["status"], "valid")
            malformed = groups["sigmoid"]["torch"]
            del malformed["test_frames"][0]["Input value"]
            (scfs / "partial.json").write_text(json.dumps(malformed), encoding="utf-8")
            mixed = groups["sigmoid"]["tf"]
            mixed["test_frames"][1]["Framework"] = "torch"
            (scfs / "mixed.json").write_text(json.dumps(mixed), encoding="utf-8")
            stale = groups["angle"]["mindspore"]
            stale["test_oracle"]["status"] = "valid"
            (scfs / "stale.json").write_text(json.dumps(stale), encoding="utf-8")
            old = {"operator_name": "sigmoid", "test_frames": [{"framework": "torch", "input": "float32"}]}
            (scfs / "old.json").write_text(json.dumps(old), encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()) as errors, \
                    patch.object(generate_tests, "call_llm_for_code_gen", return_value="# stub") as gen, \
                    patch.object(generate_tests, "OpenAI", Mock()), \
                    patch.object(sys, "argv", ["generate", "--input_scf_dir", str(scfs),
                                 "--api_doc", str(PHASE1 / "aligned_documentation.json"),
                                 "--output_dir", str(output), "--api_key", "offline"]):
                generate_tests.main()
            self.assertIn("Missing Framework", errors.getvalue())
            self.assertEqual(gen.call_count, len(paths))
            self.assertTrue(all(call.args[3] == 0.3 for call in gen.call_args_list))
            prompts = [call.args[2] for call in gen.call_args_list]
            self.assertTrue(any("torch.nn.functional.sigmoid" in prompt and
                                "sigmoid(input) -> Tensor" in prompt for prompt in prompts))
            self.assertIn("Mixed frameworks", errors.getvalue())
            self.assertIn("Missing or non-string", errors.getvalue())
            self.assertIn("without an expected-error", errors.getvalue())
            self.assertEqual(len(list(output.glob("*/*.py"))), len(paths))
            self.assertEqual({p.name for p in output.iterdir()}, {"torch", "tf", "mindspore", "paddle"})


if __name__ == "__main__":
    unittest.main()
