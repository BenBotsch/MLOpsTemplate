"""What every record has in common, and how the inputs of a model follow from its fields."""

from typing import Literal, get_args, get_origin

from pydantic import BaseModel, ConfigDict


class BaseRecord(BaseModel):
    """Base of the domain's record: rejects unknown fields, NaN and infinity."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


def numeric_fields(record: type[BaseRecord]) -> tuple[str, ...]:
    """The ``float`` fields of a record, in their order.

    Raises:
        TypeError: If a field is neither a ``float`` nor a ``Literal`` of strings.
    """
    categories = category_fields(record)
    for name, field in record.model_fields.items():
        if name not in categories and field.annotation is not float:
            raise TypeError(f"{record.__name__}.{name} must be a float or a Literal of strings")
    return tuple(name for name in record.model_fields if name not in categories)


def category_fields(record: type[BaseRecord]) -> dict[str, tuple[str, ...]]:
    """The ``Literal`` fields of a record with their allowed values."""
    return {
        name: get_args(field.annotation)
        for name, field in record.model_fields.items()
        if get_origin(field.annotation) is Literal
        and all(isinstance(value, str) for value in get_args(field.annotation))
    }
