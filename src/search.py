from pathlib import Path
from typing_extensions import List
from tqdm import tqdm
from .arg_validation import validate_int_input
from .exceptions import LoadingError, ParseError, RetrievalError
from .loader import load_index, load_rag_dataset
from .models import MinimalSearchResults, MinimalSource, StudentSearchResults
from .retrieve import retrieve_sources
from .tokenizer import tokenize


def search(query: str, k: int) -> None:
    """Retrieve and display the highest-ranking sources for a query.

    Load the persisted BM25 index, tokenize the query and retrieve
    up to k relevant chunks. Display their source file paths and
    character offsets.

    Args:
        query: Question or search expression to retrieve sources for.
        k: Maximum number of chunks to retrieve.

    Raises:
        ParseError: If k is invalid, the query is empty or no
            matching results are found.
        LoadingError: If the index cannot be loaded.
    """

    if not query:
        raise ParseError("Invalid argument. "
                         "The query must be a valid question.")
    validate_int_input(k, name="k")
    loaded_index = load_index()
    retrieved_sources = retrieve_sources(loaded_index, query, k)

    for source in retrieved_sources:
        print(
            f"{source.file_path} [{source.first_character_index}:"
            f"{source.last_character_index}]")


def search_dataset(dataset_path: str, k: int, save_directory: str) -> None:
    """Retrieve sources for every question in a RAG dataset.

    Load the dataset and BM25 index, retrieve up to k chunks per
    question and serialize the results using the StudentSearchResults
    model. Save the resulting JSON file in the specified directory,
    using the original dataset filename.

    Args:
        dataset_path: Path to the JSON file containing the questions.
        k: Maximum number of chunks to retrieve per question.
        save_directory: Directory in which to save the search results.

    Raises:
        ParseError: If k is invalid.
        LoadingError: If the required data cannot be loaded or
            the output directory cannot be created or written to.
    """

    validate_int_input(k, name="k")
    dataset = load_rag_dataset(dataset_path)
    loaded_index = load_index()
    output_dir = Path(save_directory)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        raise LoadingError("Error: path invalid or general system I/O error.")
    filename = Path(dataset_path).name

    if k > len(loaded_index.corpus):
        k = len(loaded_index.corpus)

    search_results: List[MinimalSearchResults] = []

    for item in tqdm(dataset.rag_questions,
                     bar_format="{desc}{percentage:3.0f}%|{bar:30}{r_bar}",
                     desc=f"{'Searching:':<12}",
                     unit=" questions"):
        query = item.question
        retrieved_sources = retrieve_sources(loaded_index, query, k)
        search_result = MinimalSearchResults(
            question_id=item.question_id,
            question=item.question,
            retrieved_sources=retrieved_sources)
        search_results.append(search_result)

    output_text = StudentSearchResults(search_results=search_results, k=k)
    filepath = output_dir / filename
    json_text = output_text.model_dump_json(indent=2)
    try:
        filepath.write_text(json_text, encoding="utf-8")
    except (PermissionError, OSError) as e:
        raise LoadingError("Cannot write to output file.") from e

    print(f"Saved student_search_results to {filepath}")
