# SpectraDL

[ISSTA 2026 paper](https://doi.org/10.1145/3832194) · [Citation](#citation)

SpectraDL is a historical issue-driven, test specification-assisted transfer
testing approach for deep learning frameworks via LLMs.

The public artifact follows the camera-ready paper's workflow:

```text
TSL extraction -> FCF abstraction + dual retrieval -> SCF construction -> executable tests
```

SpectraDL uses operator documentation to build Test Specification Language
(TSL) files, abstracts historical issues into Fault Composite Frames (FCFs),
retrieves structurally or semantically related target operators, constructs
Suspicious Composite Frames (SCFs), and generates executable tests.

## Repository Layout

```text
1_test_specification_extraction/          TSL extraction from aligned docs
2_Pattern_Abstraction&Target_Retrieval/   FCF abstraction and target retrieval
3_Test_Case_Generation&Execution/         SCF construction and test generation
spectradl/                                Shared schemas and retrieval utilities
docs/                                     Pipeline, schema, and reproducibility notes
```

The historical phase directories are kept so the artifact remains easy to map
to the paper. Shared logic now lives in `spectradl/` to avoid duplicated
retrieval implementations.

## Setup

```bash
pip install -r requirements.txt
```

For a lightweight syntax check:

```bash
python -m py_compile \
  1_test_specification_extraction/extract_specs.py \
  2_Pattern_Abstraction\&Target_Retrieval/abstract_patterns.py \
  3_Test_Case_Generation\&Execution/bug_pattern_transfer.py \
  spectradl/retrieval.py \
  spectradl/schemas.py \
  spectradl/schemas.py
```

OpenAI-backed stages read the API key from `--api_key` or `OPENAI_API_KEY`.
Use `--base_url` only when you intentionally need an OpenAI-compatible endpoint.

## Phase 1: TSL Extraction

```bash
cd 1_test_specification_extraction
python extract_specs.py \
  --input_file aligned_documentation.json \
  --prompt_file generation_prompt.txt \
  --output_dir operator_test_specifications \
  --api_key "$OPENAI_API_KEY"
```

This stage extracts operator TSL files from aligned cross-framework
documentation.

## Phase 2: FCF Abstraction and Target Retrieval

```bash
cd ../2_Pattern_Abstraction\&Target_Retrieval
python abstract_patterns.py \
  --issues_file historical_issues.json \
  --tsl_dir ../1_test_specification_extraction/operator_test_specifications \
  --output_dir bug_patterns \
  --api_key "$OPENAI_API_KEY"
```

The output JSON files are FCFs with the shared schema in `spectradl.schemas`.

To inspect dual-retrieval targets for a source operator:

```bash
python target_operator_retrieval.py \
  --target_op asin \
  --tsl_dir ../1_test_specification_extraction/operator_test_specifications
```

The retrieval implementation is shared by Phase 2 and Phase 3 through
`spectradl.retrieval`.

## Phase 3: SCF Construction and Test Generation

```bash
cd ../3_Test_Case_Generation\&Execution
python bug_pattern_transfer.py \
  --source_fcf ../2_Pattern_Abstraction\&Target_Retrieval/bug_patterns/pattern_138327_asin.json \
  --tsl_dir ../1_test_specification_extraction/operator_test_specifications \
  --api_doc ../1_test_specification_extraction/aligned_documentation.json \
  --output_dir scf_outputs \
  --api_key "$OPENAI_API_KEY"
```

`--source_issue` and `--openai_key` remain as backward-compatible aliases, but
new commands should use `--source_fcf` and `--api_key`.

Use a fresh output directory for each run. Transfer writes a separate SCF for
the source and each mapped target on every framework supported by both the TSL
and the API documentation. For example, `138327_asin_STRUCT_sigmoid_torch.json`
contains the full frame sequence for one framework. Transfer reports skipped
targets and refuses to overwrite an existing SCF. See the
[reproduction notes](docs/reproducibility.md) for changes to candidate counts.

Generate executable tests from SCFs using the same API documentation and TSLs:

```bash
python generate_tests.py \
  --input_scf_dir scf_outputs \
  --api_doc ../1_test_specification_extraction/aligned_documentation.json \
  --output_dir generated_tests \
  --api_key "$OPENAI_API_KEY"
```

`--input_stf_dir` is kept as a backward-compatible alias.
Pass the same `--tsl_dir` to both commands when using custom specifications.

The generator includes the framework's API documentation and examples in the
prompt. The code-generation temperature defaults to 0.3. Pass
`--temperature default` to omit the parameter if the backend requires its
own sampling settings. Record any override when comparing runs.
Generated scripts with syntax errors are saved and counted in the summary.
The generator does not execute the scripts.

Run the offline regression tests from the repository root with NumPy and SciPy.

```bash
python -m unittest discover -s tests -v
```

## Paper Alignment Notes

- TSL extraction follows the Category-Partition Method over aligned operator
  documentation.
- FCF abstraction stores reusable bug-triggering logic from historical issues.
- Dual retrieval combines structural input-space similarity and semantic intent.
- SCF construction adapts FCFs to target operators and records expected handled
  exceptions when target constraints are intentionally violated.
- Validity rate should be interpreted as executability under the oracle, not as
  test informativeness alone.

## Citation

If you use SpectraDL in your research, please cite the paper.

Shifan Liu, Chang-ai Sun, Fulei Wu, and Wing Kwong Chan. 2026.
SpectraDL: A Historical Issue-Driven, Test Specification-Assisted Transfer Testing Approach for Deep Learning Frameworks via LLMs.
*Proc. ACM Softw. Eng.* 3, ISSTA, Article ISSTA103 (October 2026), 21 pages.
[https://doi.org/10.1145/3832194](https://doi.org/10.1145/3832194)

### BibTeX

```bibtex
@article{liu2026spectradl,
  author    = {Liu, Shifan and Sun, Chang-ai and Wu, Fulei and Chan, Wing Kwong},
  title     = {{SpectraDL}: A Historical Issue-Driven, Test Specification-Assisted Transfer Testing Approach for Deep Learning Frameworks via {LLMs}},
  journal   = {Proceedings of the ACM on Software Engineering},
  year      = {2026},
  month     = oct,
  volume    = {3},
  number    = {ISSTA},
  articleno = {ISSTA103},
  numpages  = {21},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3832194},
  url       = {https://doi.org/10.1145/3832194}
}
```
