import bm25s
from bm25s import BM25
from pathlib import Path
from pydantic import BaseModel, ValidationError
from typing import TypeVar
from .exceptions import LoadingError


T = TypeVar("T", bound=BaseModel)


def load_json(filepath: str, model: type[T]) -> T:
    """Load a JSON file and validate it against a Pydantic model.

    Args:
        filepath: Path to the JSON file.
        model: Pydantic model class used to validate the contents.

    Returns:
        An instance of the supplied model containing the validated data.

    Raises:
        LoadingError: If the file cannot be read or its contents
            cannot be validated against the supplied model.
    """

    try:
        with open(filepath, "r", encoding="utf-8") as file:
            json_text = file.read()
    except (OSError, UnicodeDecodeError) as e:
        raise LoadingError(f"{e}") from e

    try:
        validated_json = model.model_validate_json(json_text)
    except ValidationError as e:
        print(f"{e.error_count()} error(s) detected. "
              "Showing the first 5:")
        for error in e.errors()[:5]:
            print(error['loc'], error['msg'], error['type'])
        print(f"... {e.error_count() - 5} additional errors omitted.")
        raise LoadingError(
            "Could not validate JSON file."
        ) from e

    return validated_json


def load_index() -> BM25:
    """Load the persisted BM25 index and its associated chunk data.

    Returns:
        The loaded BM25 retriever with its corpus.

    Raises:
        LoadingError: If the index cannot be found or accessed,
            or if its associated chunk data is missing.
    """

    dir_path = Path("data/processed/")
    if not dir_path.is_dir():
        raise LoadingError("Unable to find data/processed/ directory. "
                           "Run the index command first.")
    try:
        reloaded_retriever = bm25s.BM25.load(
            "data/processed/", load_corpus=True)
    except OSError as e:
        raise LoadingError(f"{e}") from e
    if (
        reloaded_retriever.corpus is None
            or len(reloaded_retriever.corpus) == 0
            ):
        raise LoadingError("The index in data/processed/ has no chunk data. "
                           "Run the command index again.")
    return reloaded_retriever
