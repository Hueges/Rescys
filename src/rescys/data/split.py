"""Leave-one-out split.

For a user sequence ``s = [i_1, ..., i_T]``:
- train: ``s[:-2]``
- valid: history ``s[:-2]``, target ``s[-2]``
- test:  history ``s[:-1]``, target ``s[-1]``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Split = Literal["valid", "test"]


@dataclass
class EvalSet:
    """Histories and one target item per user, for a single split."""

    users: list[int]
    histories: list[list[int]]
    targets: list[int]

    def __len__(self) -> int:
        return len(self.users)


@dataclass
class LeaveOneOut:
    train: dict[int, list[int]]
    valid: EvalSet
    test: EvalSet

    def eval_set(self, split: Split) -> EvalSet:
        if split == "valid":
            return self.valid
        if split == "test":
            return self.test
        raise ValueError(f"unknown split: {split!r}")


def leave_one_out(sequences: dict[int, list[int]]) -> LeaveOneOut:
    """Split every user's sequence. Users with fewer than 3 interactions are skipped."""
    train: dict[int, list[int]] = {}
    valid = EvalSet([], [], [])
    test = EvalSet([], [], [])
    for user, seq in sorted(sequences.items()):
        if len(seq) < 3:
            continue
        train[user] = seq[:-2]
        valid.users.append(user)
        valid.histories.append(seq[:-2])
        valid.targets.append(seq[-2])
        test.users.append(user)
        test.histories.append(seq[:-1])
        test.targets.append(seq[-1])
    return LeaveOneOut(train=train, valid=valid, test=test)
