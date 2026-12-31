# Data Schemas

## FCF

Fault Composite Frames are produced by Phase 2.

Required fields:

- `artifact_type`: `FCF`
- `operator_name`
- `test_frames`
- `test_oracle`
- `source_issue`

Legacy input with `operator name` is still accepted by `FaultCompositeFrame`.

## SCF

Suspicious Composite Frames are produced by Phase 3.

Required fields:

- `artifact_type`: `SCF`
- `operator_name`: target operator
- `source_operator_name`
- `test_frames`
- `test_oracle`
- `transfer_mode`: `source`, `structural`, or `semantic`
- `retrieval_scores`
- `source_issue`

One SCF covers one framework. A `source` SCF preserves the original
operator. All copies preserve the frame order and the device of each frame.
The `metadata.target_frame_validation` list contains the one-based index,
validity flag and reason for each frame. When structural transfer approximates
a choice, `metadata.projected_choices` records both labels and the frame index.

## Test Oracle

Required fields:

- `description`
- `expected_behavior`
- `status`: `valid` or `expected_error`
- `violation_info`

`expected_error` represents a controlled exception accepted by the oracle. It
is part of the camera-ready validity-rate definition.
