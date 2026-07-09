from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional


def _normalise_status(status: str) -> str:
    return str(status or "valid").strip().lower().replace(" ", "_")


@dataclass
class TestOracle:
    """Oracle attached to an FCF or SCF.

    The status values follow the camera-ready paper's validity-rate wording:
    executable frames may either complete normally or raise an expected handled
    exception accepted by the oracle.
    """

    description: str
    expected_behavior: str
    status: str = "valid"
    violation_info: str = ""
    __test__ = False

    def __post_init__(self) -> None:
        self.status = _normalise_status(self.status)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TestOracle":
        return cls(
            description=str(payload.get("description", "")),
            expected_behavior=str(payload.get("expected_behavior", "")),
            status=str(payload.get("status", "valid")),
            violation_info=str(payload.get("violation_info", "")),
        )

    @classmethod
    def expected_error(cls, violation_info: str, description: str = "") -> "TestOracle":
        return cls(
            description=description,
            expected_behavior="Expect Error",
            status="expected_error",
            violation_info=violation_info,
        )

    def to_dict(self) -> Dict[str, str]:
        return {
            "description": self.description,
            "expected_behavior": self.expected_behavior,
            "status": self.status,
            "violation_info": self.violation_info,
        }


@dataclass
class FaultCompositeFrame:
    """Paper-level Fault Composite Frame (FCF)."""

    operator_name: str
    test_frames: List[Dict[str, Any]]
    test_oracle: TestOracle
    source_issue: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        source_issue: Optional[str] = None,
    ) -> "FaultCompositeFrame":
        oracle_payload = payload.get("test_oracle", {})
        oracle = (
            oracle_payload
            if isinstance(oracle_payload, TestOracle)
            else TestOracle.from_dict(oracle_payload)
        )
        operator_name = payload.get("operator_name", payload.get("operator name", ""))
        return cls(
            operator_name=str(operator_name),
            test_frames=copy.deepcopy(list(payload.get("test_frames", []))),
            test_oracle=oracle,
            source_issue=str(source_issue or payload.get("source_issue", "")),
            metadata=copy.deepcopy(dict(payload.get("metadata", {}))),
        )

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "artifact_type": "FCF",
            "operator_name": self.operator_name,
            "test_frames": copy.deepcopy(self.test_frames),
            "test_oracle": self.test_oracle.to_dict(),
            "metadata": copy.deepcopy(self.metadata),
        }
        if self.source_issue:
            payload["source_issue"] = self.source_issue
        return payload


@dataclass
class SuspiciousCompositeFrame:
    """Paper-level Suspicious Composite Frame (SCF)."""

    operator_name: str
    source_operator_name: str
    test_frames: List[Dict[str, Any]]
    test_oracle: TestOracle
    transfer_mode: str
    source_issue: str = ""
    retrieval_scores: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_fcf(
        cls,
        fcf: FaultCompositeFrame,
        target_operator_name: str,
        test_frames: List[Dict[str, Any]],
        transfer_mode: str,
        retrieval_scores: Optional[Mapping[str, float]] = None,
        test_oracle: Optional[TestOracle] = None,
    ) -> "SuspiciousCompositeFrame":
        return cls(
            operator_name=target_operator_name,
            source_operator_name=fcf.operator_name,
            test_frames=copy.deepcopy(test_frames),
            test_oracle=copy.deepcopy(test_oracle or fcf.test_oracle),
            transfer_mode=str(transfer_mode).strip().lower(),
            source_issue=fcf.source_issue,
            retrieval_scores=dict(retrieval_scores or {}),
            metadata=copy.deepcopy(fcf.metadata),
        )

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "artifact_type": "SCF",
            "operator_name": self.operator_name,
            "source_operator_name": self.source_operator_name,
            "test_frames": copy.deepcopy(self.test_frames),
            "test_oracle": self.test_oracle.to_dict(),
            "transfer_mode": self.transfer_mode,
            "retrieval_scores": copy.deepcopy(self.retrieval_scores),
            "metadata": copy.deepcopy(self.metadata),
        }
        if self.source_issue:
            payload["source_issue"] = self.source_issue
        return payload
