from typing import TypedDict, NotRequired


class ReceiptState(TypedDict):
    # Input and current receipt data
    result: dict

    # Validation results
    count_result: NotRequired[dict]
    consistency_result: NotRequired[dict]

    # Correction tracking
    recovery_attempts: NotRequired[int]
    recovery_history: NotRequired[list[dict]]