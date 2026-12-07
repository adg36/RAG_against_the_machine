from bm25s import BM25
from typing_extensions import List
from .exceptions import ParseError
from .models import MinimalSource
from .tokenizer import tokenize


def retrieve_sources(index: BM25, query: str, k: int) -> List[MinimalSource]:
    """Retrieve the highest-ranking source chunks for a query.

    Tokenize the query, retrieve matching chunks from the BM25
    index and convert their metadata into MinimalSource objects.
    Exclude results with zero relevance scores.

    Args:
        index: Loaded BM25 index containing source metadata.
        query: Search query.
        k: Maximum number of sources to retrieve.

    Returns:
        List of retrieved sources ranked by relevance.
        An empty list if no matching sources are found.

    Raises:
        ParseError: If the query contains no usable tokens.
    """

    query_tokens = [tokenize(query)]
    if len(query_tokens[0]) == 0:
        raise ParseError("Invalid query. No usable tokens.")

    if k > len(index.corpus):
        k = len(index.corpus)

    retrieved_sources: List[MinimalSource] = []
    results, scores = index.retrieve(query_tokens, k=k)
    for i in range(results.shape[1]):
        doc, score = results[0, i], scores[0, i]
        if score == 0:
            break
        minimal_source = MinimalSource(
            file_path=doc['path'],
            first_character_index=doc['first_character_index'],
            last_character_index=doc['last_character_index']
        )
        retrieved_sources.append(minimal_source)
    return retrieved_sources
