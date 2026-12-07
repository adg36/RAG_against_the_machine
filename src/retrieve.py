from bm25s import BM25
from typing_extensions import List
from .exceptions import ParseError, RetrievalError
from .models import MinimalSource
from .tokenizer import tokenize


def retrieve_sources(index: BM25, query: str, k: int) -> List[MinimalSource]:

    query_tokens = [tokenize(query)]
    if len(query_tokens[0]) == 0:
        raise ParseError("Invalid query. No usable tokens.")

    if k > len(index.corpus):
        k = len(index.corpus)

    retrieved_sources: List[MinimalSource] = []
    results, scores = index.retrieve(query_tokens, k=k)
    for i in range(results.shape[1]):
        doc, score = results[0, i], scores[0, i]
        if i == 0 and score == 0:
            raise RetrievalError("Unsuccessful retrieval. "
                                 "No matching documents were found.")
        if score == 0:
            break
        minimal_source = MinimalSource(
            file_path=doc['path'],
            first_character_index=doc['first_character_index'],
            last_character_index=doc['last_character_index']
        )
        retrieved_sources.append(minimal_source)
    return retrieved_sources
