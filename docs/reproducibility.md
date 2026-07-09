# Reproducibility Notes

## Offline Checks

These checks do not call OpenAI and do not install deep-learning frameworks:

```bash
python -m py_compile \
  1_test_specification_extraction/extract_specs.py \
  2_Pattern_Abstraction\&Target_Retrieval/abstract_patterns.py \
  3_Test_Case_Generation\&Execution/bug_pattern_transfer.py \
  spectradl/retrieval.py \
  spectradl/schemas.py
```

The public artifact does not include internal test files. The command above is
only a lightweight syntax check for the released scripts and shared modules.

## LLM-Backed Steps

The following steps require `OPENAI_API_KEY` or `--api_key`:

- TSL extraction
- FCF abstraction
- semantic SCF synthesis
- executable test generation

The scripts do not default to a proxy endpoint. Use `--base_url` only when an
OpenAI-compatible endpoint is intentionally required.

## Full Experimental Runs

Full evaluation requires framework-specific environments for PyTorch,
TensorFlow, PaddlePaddle, and MindSpore. It may also require GPU devices for
device-inconsistency tests.

The camera-ready paper reports one full comparison trial. Fixed targets,
structured historical seeds, extracted constraints, a unified LLM backend, and
low-temperature extraction/abstraction reduce stochasticity, but repeated trials
would provide stronger statistical confidence.

## Validity Interpretation

Validity rate measures executability under the oracle. Expected handled
exceptions count as valid only when they are explicitly anticipated and checked.
Validity should not be read as a direct proxy for test informativeness.
