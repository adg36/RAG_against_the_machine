from bm25s import BM25
from pathlib import Path
from tqdm import tqdm
from transformers import TextGenerationPipeline
from typing import Final
from typing_extensions import List
import re
from .arg_validation import validate_int_input
from .exceptions import ParseError, LoadingError
from .loader import load_generator, load_index, load_json
from .models import (
    MinimalAnswer, MinimalSource,
    StudentSearchResults, StudentSearchResultsAndAnswer)
from .retrieve import retrieve_sources

CONTEXT_WINDOW: Final[int] = 32768
MAX_NEW_TOKENS: Final[int] = 256


def answer(query: str, k: int) -> None:
    """Retrieve relevant sources and generate an answer to a query.

    Load the persisted BM25 index, retrieve up to k relevant sources
    and initialize the language model. Generate and display an answer
    based on the retrieved context.

    Args:
        query: Question to answer.
        k: Maximum number of sources to retrieve.

    Raises:
        ParseError: If an argument or source offset is invalid.
        LoadingError: If required sources cannot be loaded.
    """

    if not query:
        raise ParseError("Invalid argument. "
                         "The query must be a valid question.")
    validate_int_input(k, name="k")
    index: BM25 = load_index()
    retrieved_sources = retrieve_sources(index, query, k)

    generator: TextGenerationPipeline = load_generator()

    answer = generate_answer(generator, query, retrieved_sources)
    print(answer)


def answer_dataset(
        student_search_results_path: str,
        save_directory: str
        ) -> None:
    """Generate answers for previously retrieved search results.

    Load the search results and initialize the language model once.
    Generate an answer for each question using its retrieved sources
    and serialize the results using the StudentSearchResultsAndAnswer
    model. Save the resulting JSON file using the original filename.

    Args:
        student_search_results_path: Path to the JSON file containing
            the previously retrieved search results.
        save_directory: Directory in which to save the generated answers.

    Raises:
        LoadingError: If required sources cannot be loaded.
        ParseError: If a retrieved source contains invalid offsets.
    """

    student_search_results = load_json(
        student_search_results_path, StudentSearchResults)
    output_dir: Path = Path(save_directory)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise LoadingError(f"{e}") from e
    filename = Path(student_search_results_path).name

    generator: TextGenerationPipeline = load_generator()

    answers: List[MinimalAnswer] = []

    for item in tqdm(student_search_results.search_results,
                     bar_format="{desc}{percentage:3.0f}%|{bar:30}{r_bar}",
                     desc=f"{'Answering:':<12}",
                     unit=" questions"):
        answer = generate_answer(
            generator, item.question, item.retrieved_sources)
        answer_result = MinimalAnswer(
            question_id=item.question_id,
            question=item.question,
            retrieved_sources=item.retrieved_sources,
            answer=answer)
        answers.append(answer_result)

    output_text = StudentSearchResultsAndAnswer(
        search_results=answers,
        k=student_search_results.k)
    filepath = output_dir / filename
    json_text = output_text.model_dump_json(indent=2)
    try:
        filepath.write_text(json_text, encoding="utf-8")
    except (OSError, UnicodeError) as e:
        raise LoadingError(f"{e}") from e

    total_questions = student_search_results.search_results
    print(f"Loaded {len(total_questions)} questions... "
          f"Processed {len(answers)} of {len(total_questions)} questions")
    print(f"Saved student_search_results_and_answer to {filepath}")


def generate_answer(
        generator: TextGenerationPipeline,
        query: str,
        retrieved_sources: List[MinimalSource]
        ) -> str:
    """Generate an answer grounded in the supplied source passages.

    Build a prompt containing the question and retrieved context.
    If the prompt exceeds the available token budget, progressively
    discard the lowest-ranking sources until it fits. Generate an
    answer and remove the model's thinking tags from the output.

    Args:
        generator: Initialized text generation pipeline.
        query: Question to answer.
        retrieved_sources: Source passages ordered by decreasing
            retrieval relevance.

    Returns:
        The generated answer, or an explanatory message if no
        sources are available or none fit within the token budget.

    Raises:
        LoadingError: If the tokenizer is unavailable or a source
            file cannot be read.
        ParseError: If a retrieved source contains invalid offsets.
    """

    end_ix = len(retrieved_sources)
    if end_ix == 0:
        return "Unable to answer the question due to lack of sources."

    context = build_context_from_sources(retrieved_sources)
    prompt = build_prompt(context, query)

    messages = [
        {"role": "user", "content": f"{prompt} /no_think"},
    ]
    tokenizer = generator.tokenizer
    if tokenizer is None:
        raise LoadingError("Unable to proceed without a tokenizer.")
    tokens = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True
        )
    total_tokens = len(tokens["input_ids"]) + MAX_NEW_TOKENS  # type: ignore
    while total_tokens > CONTEXT_WINDOW:
        end_ix -= 1
        if end_ix == 0:
            return "Unable to answer within the available token budget."
        context = build_context_from_sources(retrieved_sources[:end_ix])
        prompt = build_prompt(context, query)
        messages = [
                {"role": "user", "content": f"{prompt} /no_think"},
            ]
        tokens = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True
                )
    if end_ix < len(retrieved_sources):
        print("\nToken budget exceeded. "
              f"Context reduced from {len(retrieved_sources)} "
              f"to {end_ix} sources")
    messages = generator(
        messages, max_new_tokens=MAX_NEW_TOKENS)[0]["generated_text"]

    answer = messages[-1]["content"]
    no_think_answer = re.sub("<think>.*?</think>", "", answer, flags=re.DOTALL)
    clean_answer = no_think_answer.strip()

    return clean_answer


def build_context_from_sources(
        retrieved_sources: List[MinimalSource]
        ) -> str:
    """Build a formatted context from retrieved source passages.

    Read each source passage using its file path and character
    offsets. Combine the passages into a numbered context string,
    preserving their retrieval order.

    Args:
        retrieved_sources: Source passages to include in the context.

    Returns:
        The formatted context string, or an empty string if no
        sources are supplied.

    Raises:
        LoadingError: If a source file cannot be read.
        ParseError: If a source contains invalid character offsets.
    """

    context = ""

    for i, source in enumerate(retrieved_sources):
        chunk = retrieve_chunk(
            source.file_path,
            source.first_character_index,
            source.last_character_index)
        context += f"\nSource {i + 1}:\n{chunk}\n"
    return context


def build_prompt(context: str, query: str) -> str:
    """Construct a prompt for source-grounded answer generation.

    Combine instructions, retrieved context and the question into
    a prompt that directs the language model to answer concisely
    in English using the supplied evidence.

    Args:
        context: Formatted context containing retrieved source passages.
        query: Question to answer.

    Returns:
        The complete prompt to pass to the language model.
    """

    instructions = ("Instructions:\n"
                    "Please answer the following query in English, "
                    "based on the supplied sources "
                    "in a concise and direct manner. "
                    "If the context is insufficient, "
                    "please say so.\n"
                    "Context:\n")

    prompt = instructions + context
    prompt = f"{prompt}\nQuestion:\n{query}"

    return prompt


def retrieve_chunk(path: str, start: int, end: int) -> str:
    """Extract a source passage using character offsets.

    Read the source file using UTF-8 encoding and extract the
    substring delimited by the supplied character indices.

    Args:
        path: Path to the source file.
        start: Inclusive starting character index.
        end: Exclusive ending character index.

    Returns:
        The extracted source passage.

    Raises:
        LoadingError: If the source file cannot be read or decoded.
        ParseError: If the character offsets do not delimit a valid,
            nonempty passage within the file.
    """

    if start < 0:
        raise ParseError("Start index must be non-negative.")
    if end <= start:
        raise ParseError("End index must be larger than start index.")
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
            if len(text) <= 0:
                raise ParseError("Source file is empty.")
            if end > len(text):
                raise ParseError("End index is greater than file length.")
            chunk = text[start:end]
    except (OSError, UnicodeError) as e:
        raise LoadingError(f"{e}") from e
    return chunk
