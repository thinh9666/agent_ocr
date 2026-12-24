from typing import Literal
from pydantic import BaseModel, Field


class LabelCorrection(BaseModel):
    region_id: int
    old_label_id: int
    new_label_id: int
    reason: str


class CorrectionDecision(BaseModel):
    decision: Literal[
        "correct_labels",
        "no_change",
        "need_more_evidence",
    ]

    reason: str

    corrections: list[LabelCorrection] = Field(
        description="Proposed label corrections"
    )

    region_ids: list[int] = Field(
        description="Regions requiring additional evidence"
    )