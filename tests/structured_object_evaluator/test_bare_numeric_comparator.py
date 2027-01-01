"""Regression for #579: bare int/float fields must use NumericComparator."""

from typing import Optional

import pytest

from stickler import ComparableField, StructuredModel
from stickler.comparators.numeric import NumericComparator


class BareFloat(StructuredModel):
    x: Optional[float] = None


class BareInt(StructuredModel):
    n: Optional[int] = None


class ComparableFloat(StructuredModel):
    x: Optional[float] = ComparableField()


@pytest.mark.parametrize(
    "model_factory, left, right, expected_score",
    [
        (BareFloat, float("inf"), float("-inf"), 0.0),
        (BareFloat, 1000.0, -1000.0, 0.0),
        (ComparableFloat, float("inf"), float("-inf"), 0.0),
        (BareInt, 5, -5, 0.0),
    ],
)
def test_bare_numeric_fields_use_numeric_comparator(
    model_factory, left, right, expected_score
):
    gt = model_factory(x=left) if model_factory is not BareInt else model_factory(n=left)
    pred = (
        model_factory(x=right)
        if model_factory is not BareInt
        else model_factory(n=right)
    )
    assert gt.compare_with(pred)["overall_score"] == expected_score


def test_explicit_numeric_comparator_unchanged():
    class Num(StructuredModel):
        x: Optional[float] = ComparableField(comparator=NumericComparator())

    assert (
        Num(x=float("inf")).compare_with(Num(x=float("-inf")))["overall_score"] == 0.0
    )


def test_to_json_schema_names_numeric_for_bare_float():
    schema = BareFloat.to_json_schema()
    field = schema["properties"]["x"]
    assert field["x-aws-stickler-comparator"] == "NumericComparator"