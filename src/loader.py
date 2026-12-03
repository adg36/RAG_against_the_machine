import bm25s
import os
from bm25s import BM25
from pydantic import ValidationError
from .exceptions import LoadingError
from .models import RagDataset, StudentSearchResults


def load_rag_dataset(filepath: str) -> RagDataset:

    try:
        with open(filepath, "r") as file:
            json_dataset = file.read()
    except PermissionError as e:
        raise LoadingError(
            "Dataset file does not have reading permissions."
        ) from e
    except FileNotFoundError as e:
        raise LoadingError(
            "Dataset file could not be found. "
            "Have you tried running index first?\n"
            "If you have, please make sure the datasets "
            "are inside the data/ directory."
        ) from e

    try:
        validated_dataset = RagDataset.model_validate_json(json_dataset)
    except ValidationError as e:
        print(f"{e.error_count()} error(s) detected:")
        for error in e.errors():
            print(error['msg'], error['type'])
        raise LoadingError(
            "Could not validate JSON file."
        ) from e

    return validated_dataset


def load_student_search_results(filepath: str) -> StudentSearchResults:

    try:
        with open(filepath, "r") as file:
            json_results = file.read()
    except PermissionError as e:
        raise LoadingError(
            "Dataset file does not have reading permissions."
        ) from e
    except FileNotFoundError as e:
        raise LoadingError(
            "Search results file could not be found. "
            "Have you tried running index and search first?"
        ) from e

    try:
        validated_results = (
            StudentSearchResults.model_validate_json(json_results))
    except ValidationError as e:
        print(f"{e.error_count()} error(s) detected:")
        for error in e.errors():
            print(error['msg'], error['type'])
        raise LoadingError(
            "Could not validate JSON file."
        ) from e

    return validated_results


def load_index() -> BM25:
    if not os.path.exists("data/processed/"):
        raise LoadingError("Unable to find data/processed/ directory. "
                           "Run the index command first.")
    try:
        reloaded_retriever = bm25s.BM25.load(
            "data/processed/", load_corpus=True)
    except FileNotFoundError:
        raise LoadingError("No index found in data/processed/. "
                           "Run the command index again.")
    except PermissionError:
        raise LoadingError("Index file does not have the required permissions")
    if reloaded_retriever.corpus is None:
        raise LoadingError("The index in data/processed/ has no chunk data. "
                           "Run the command index again.")
    return reloaded_retriever
