"""Provide the command-line interface for the RAG application.

Expose indexing, retrieval, evaluation and answer-generation commands
through Python Fire. Handle application-specific errors and terminate
with a nonzero exit status when a command fails.
"""

import fire
import sys
from typing_extensions import Any, Dict
from .answer import answer, answer_dataset
from .evaluate import evaluate
from .exceptions import RagError
from .index import index
from .search import search, search_dataset


if __name__ == "__main__":
    commands: Dict[str, Any] = {
        "index": index,
        "search": search,
        "search_dataset": search_dataset,
        "answer": answer,
        "answer_dataset": answer_dataset,
        "evaluate": evaluate
    }

    try:
        fire.Fire(component=commands)
    except RagError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
