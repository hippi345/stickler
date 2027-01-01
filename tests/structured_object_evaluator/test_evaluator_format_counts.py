"""Regression for #434: evaluator_format metrics must come from confusion counts."""

from typing import List, Optional

from stickler import ComparableField, StructuredModel
from stickler.comparators import LevenshteinComparator


class AllEmpty(StructuredModel):
    a: Optional[str] = None
    tags: Optional[List[str]] = None


class OneString(StructuredModel):
    a: Optional[str] = ComparableField(
        comparator=LevenshteinComparator(), threshold=0.9, clip_under_threshold=False
    )


def test_all_tn_overall_uses_counts_without_confusion_matrix():
    result = AllEmpty().compare_with(AllEmpty(), evaluator_format=True)
    overall = result["overall"]
    assert overall["precision"] == 0.0
    assert overall["recall"] == 0.0
    assert overall["anls_score"] == 1.0


def test_fd_scalar_field_uses_counts_not_score_conversion():
    gt = OneString(a="banana")
    pred = OneString(a="banxxx")
    field = gt.compare_with(pred, evaluator_format=True)["fields"]["a"]
    assert field["precision"] == 0.0
    assert field["recall"] == 0.0
    assert field["anls_score"] == 0.5