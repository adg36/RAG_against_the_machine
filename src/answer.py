from bm25s import BM25
from pathlib import Path
from tqdm import tqdm
from transformers import pipeline
from typing_extensions import List
import re
from .arg_validation import validate_int_input
from .exceptions import ParseError, LoadingError
from .loader import load_index, load_student_search_results
from .models import MinimalAnswer, StudentSearchResultsAndAnswer
from .tokenizer import tokenize

CONTEXT_WINDOW = 32768
MAX_NEW_TOKENS = 256


def answer(query: str, k: int) -> None:

    validate_int_input(k, name="k")
    if not query:
        raise ParseError("Invalid argument. "
                         "The query must be a valid question.")

    loaded_index: BM25 = load_index()

    if k > len(loaded_index.corpus):
        k = len(loaded_index.corpus)

    query_tokens = [tokenize(query)]

    if len(query_tokens) == 0:
        raise ParseError("Invalid query.")

    model_name = "Qwen/Qwen3-0.6B"

    generator = pipeline(
        "text-generation",
        model_name,
        dtype="auto",
        device="cpu",
    )

    answer = generate_answer(generator, query, loaded_index, query_tokens, k)
    print(answer)


def answer_dataset(
        student_search_results_path: str,
        save_directory: str
        ) -> None:
    student_search_results = load_student_search_results(
        student_search_results_path)
    output_dir: Path = Path(save_directory)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        print("Error: path invalid or general system I/O error.")
        raise LoadingError
    filename = Path(student_search_results_path).name

    model_name = "Qwen/Qwen3-0.6B"

    generator = pipeline(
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
        query = item.question
        context = ""
        for i, source in enumerate(item.retrieved_sources):
            chunk = retrieve_chunk(
                source.file_path,
                source.first_character_index,
                source.last_character_index)

            context += f"\nSource {i + 1}:\n{chunk}\n"

        prompt = build_prompt(context, query)

        messages = [
            {"role": "user", "content": f"{prompt} /no_think"},
        ]
        tokens = generator.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True
                )

        while len(tokens["input_ids"]) + MAX_NEW_TOKENS >= CONTEXT_WINDOW:
            print("Token budget exceeded. Rebuilding prompt...")
            context = ""
            for i, source in enumerate(item.retrieved_sources[:-2]):
                chunk = retrieve_chunk(
                    source.file_path,
                    source.first_character_index,
                    source.last_character_index)

                context += f"\nSource {i + 1}:\n{chunk}\n"
            prompt = build_prompt(context, query)
            messages = [
                    {"role": "user", "content": f"{prompt} /no_think"},
                ]
            tokens = generator.tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True
                    )
        messages = generator(
            messages,
            max_new_tokens=MAX_NEW_TOKENS)[0]["generated_text"]

        answer = messages[-1]["content"]
        no_think_answer = re.sub(
            "<think>.*?</think>", "", answer, flags=re.DOTALL)
        clean_answer = no_think_answer.strip()
        answer_result = MinimalAnswer(
            question_id=item.question_id,
            question=item.question,
            retrieved_sources=item.retrieved_sources,
            answer=clean_answer)
        answers.append(answer_result)

    output_text = StudentSearchResultsAndAnswer(
        search_results=answers,
        k=student_search_results.k)
    filepath = output_dir / filename
    json_text = output_text.model_dump_json(indent=2)
    try:
        filepath.write_text(json_text)
    except PermissionError as e:
        raise LoadingError("Cannot write to output file.") from e

    print(f"Saved student_search_results_and_answer to {filepath}")


def generate_answer(
        generator,
        query: str,
        loaded_index: BM25,
        query_tokens: List[List[str]],
        k: int) -> str:

    context = get_context_from_index(loaded_index, query_tokens, k=k)
    prompt = build_prompt(context, query)

    messages = [
        {"role": "user", "content": f"{prompt} /no_think"},
    ]
    tokens = generator.tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True
        )

    while len(tokens["input_ids"]) + MAX_NEW_TOKENS >= CONTEXT_WINDOW:
        print("Token budget exceeded. Rebuilding prompt...")
        k -= 1
        context = get_context_from_index(loaded_index, query_tokens, k=k)
        prompt = build_prompt(context, query)
        messages = [
                {"role": "user", "content": f"{prompt} /no_think"},
            ]
        tokens = generator.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True
                )

    messages = generator(
        messages, max_new_tokens=MAX_NEW_TOKENS)[0]["generated_text"]

    answer = messages[-1]["content"]
    no_think_answer = re.sub("<think>.*?</think>", "", answer, flags=re.DOTALL)
    clean_answer = no_think_answer.strip()

    return clean_answer


def get_context_from_index(
        loaded_index: BM25,
        query_tokens: List[List[str]],
        k: int) -> str:

    results, scores = loaded_index.retrieve(query_tokens, k=k)

    context = ""

    for i in range(results.shape[1]):
        doc, score = results[0, i], scores[0, i]
        if i == 0 and score == 0:
            raise ParseError("Invalid query.")
        chunk = retrieve_chunk(
            doc['path'],
            doc['first_character_index'],
            doc['last_character_index'])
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
    with open(path) as f:
        text = f.read()
        chunk = text[start:end]
    return chunk
