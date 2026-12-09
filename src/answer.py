from bm25s import BM25
from pathlib import Path
from tqdm import tqdm
from transformers import pipeline, TextGenerationPipeline
from typing_extensions import List
import re
from .arg_validation import validate_int_input
from .exceptions import ParseError, LoadingError, TokenError
from .loader import load_index, load_json
from .models import (
    MinimalAnswer, MinimalSource,
    StudentSearchResults, StudentSearchResultsAndAnswer)
from .retrieve import retrieve_sources

CONTEXT_WINDOW = 32768
MAX_NEW_TOKENS = 256


def answer(query: str, k: int) -> None:

    if not query:
        raise ParseError("Invalid argument. "
                         "The query must be a valid question.")
    validate_int_input(k, name="k")
    index: BM25 = load_index()
    retrieved_sources = retrieve_sources(index, query, k)

    model_name = "Qwen/Qwen3-0.6B"

    generator: TextGenerationPipeline = pipeline(
        "text-generation",
        model_name,
        dtype="auto",
        device="cpu",
    )

    answer = generate_answer(generator, query, retrieved_sources)
    print(answer)


def answer_dataset(
        student_search_results_path: str,
        save_directory: str
        ) -> None:
    student_search_results = load_json(
        student_search_results_path, StudentSearchResults)
    output_dir: Path = Path(save_directory)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise LoadingError(f"{e}") from e
    filename = Path(student_search_results_path).name

    model_name = "Qwen/Qwen3-0.6B"

    generator: TextGenerationPipeline = pipeline(
        "text-generation",
        model_name,
        dtype="auto",
        device="cpu",
    )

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
    except OSError as e:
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
    end_ix = len(retrieved_sources)
    if end_ix == 0:
        return "Unable to answer the question due to lack of sources."
    while len(
        tokens["input_ids"]  # type: ignore
        ) + MAX_NEW_TOKENS > CONTEXT_WINDOW:
        if end_ix == 0:
            raise TokenError("The question and prompt instructions "
                             "exceed the available input token budget, "
                             "even without retrieved sources.")
        end_ix -= 1
        if end_ix == 0:
            raise TokenError("Unable to answer the question based on "
                             "the available sources.")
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

    context = ""

    for i, source in enumerate(retrieved_sources):
        chunk = retrieve_chunk(
            source.file_path,
            source.first_character_index,
            source.last_character_index)
        context += f"\nSource {i + 1}:\n{chunk}\n"
    return context


def build_prompt(context: str, query: str) -> str:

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
    if end <= start:
        raise ParseError("End index must be larger than start index.")
    if end - start == 1:
        raise ParseError("Chunk length must be at least 1.")
    with open(path, encoding="utf-8") as f:
        text = f.read()
        if len(text) <= 0:
            raise ParseError("Source file is empty.")
        chunk = text[start:end]
    return chunk
