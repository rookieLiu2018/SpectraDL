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

Run the regression suite from the repository root with NumPy and SciPy installed.

    python -m unittest discover -s tests -v

The suite parses every bundled TSL, checks the retrieval IDs against the
validator's category names, and exercises both accepted and rejected frames.
It also runs the transfer and generation entry points with a CPU/GPU pair.
The encoder and model calls are stubbed. Output counts measure routing to the
generator. They do not measure runtime correctness or the paper's validity rate.

## Reproducing transfers

Keep the original FCFs and results. Write SCFs to a fresh directory for each
run. A collapsed `input` field cannot recover a lost dtype, shape or value.
Record the Git revision, TSL snapshot, API documentation and thresholds.

The transfer CLI emits one SCF for each framework listed by both the operator
TSL and its API documentation. This applies to the source operator and to
each structural and semantic target. Only the framework is changed during
expansion. The mapper runs once per target, including one model request per
semantic target. The CLI reports disagreements between the two framework
lists. The bundled snapshot has six such operators.

Structural mapping preserves full category names and uses exact options first.
For value descriptions it can use shared terms and Jaccard similarity, subject
to checks for incompatible bounds and numeric domains. Approximation remains
heuristic. Review `metadata.projected_choices`. Unsupported shapes, missing
categories and unparseable target specifications are reported and skipped.
For example, the bundled asin specification has no scalar choice. A 1-D
tensor is a separate input and must not silently replace a scalar.

Each framework copy starts from the original oracle. A complete frame that
violates its target constraints triggers an expected rejection for the
relation. The metadata identifies the affected frames. Malformed input
does not count as an expected rejection. The generator rechecks frame
schemas, framework consistency and rule results before asking for code.

## Changes relative to revision 14a9d09

The revision fixes missing property declarations, ambiguous headings,
framework guards and a mismatched operator name in the bundled TSLs.
Retrieval reads complete choices including intervals, normalizes case and
discards syntactic terminal punctuation. It retains meaningful mathematical
symbols. The Jaccard and Hungarian calculations and thresholds are unchanged.

At threshold 0.7, enumerating all 80,940 directed distinct operator pairs
gives 4,074 structural candidates, compared with 4,054 on 14a9d09. There are
36 additions and 16 removals. These are candidate pairs before mapping,
validation or execution. They do not reconstruct historical experiment counts.

The offline two-frame asin fixture uses float32, a 1-D tensor and Inf.
It produces four source copies and 199 structural copies across 51 targets.
Three candidates are skipped because this input cannot be mapped without
selecting a sign for Inf or changing a real value to a complex one.
This is a synthetic regression fixture, separate from the paper's example.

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
