from transformers import pipeline
from .arg_validation import validate_int_input
from .exceptions import ParseError
from .loader import load_index
from .tokenizer import tokenize


def answer(query: str, k: int) -> None:

    validate_int_input(k, name="k")
    if not query:
        raise ParseError("Invalid argument. "
                         "The query must be a valid question.")

    loaded_index = load_index()

    if k > len(loaded_index.corpus):
        k = len(loaded_index.corpus)

    query_tokens = [tokenize(query)]

    if len(query_tokens) == 0:
        raise ParseError("Invalid query.")

    results, scores = loaded_index.retrieve(query_tokens, k=k)

    context = ""

    for i in range(results.shape[1]):
        doc, score = results[0, i], scores[0, i]
        if i == 0 and score == 0:
            raise ParseError("Invalid query.")
        context += (
            f"Chunk {i + 1}:\n"
            f"{doc['path']} [{doc['first_character_index']}:"
            f"{doc['last_character_index']}]\n")

    model_name = "Qwen/Qwen3-0.6B"

    generator = pipeline(
        "text-generation",
        model_name,
        dtype="auto",
        device="cpu",
    )

    prompt = build_prompt(context, query)
    print("Augmented prompt: ", prompt)

    messages = [
        {"role": "user", "content": f"{prompt} /no_think"},
    ]
    messages = generator(messages, max_new_tokens=100)[0]["generated_text"]
    print(messages[-1]["content"])


def build_prompt(context: str, query: str) -> str:

    instructions = ("Please answer the following query in English, "
                    "considering the supplied context "
                    "in a concise and direct manner. "
                    "If the context is insufficient, "
                    "please say so.\n")

    prompt = instructions + context + query

    return prompt
