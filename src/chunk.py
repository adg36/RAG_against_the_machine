from typing_extensions import Dict, List
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_core.documents import Document


def compute_chunk_overlap(max_chunk_size: int) -> int:
    """Calculate the overlap between consecutive chunks.

    The overlap is one sixth of the maximum chunk size,
    rounded down and capped at 15 characters.

    Args:
        max_chunk_size: Maximum chunk size in characters.

    Returns:
        Chunk overlap in characters.
    """

    if max_chunk_size / 6 > 15:
        return 15
    else:
        return max_chunk_size // 6


def perform_doc_chunking(
        file_contents: str,
        file_path: Path,
        language: str = "python",
        chunk_size: int = 2000,
        chunk_overlap: int = 15) -> List[Document]:
    """Split file contents into chunks with source metadata.

    Use language-specific separators for Python and Markdown,
    or fallback separators for other languages. Associate each
    chunk with its source file and character offsets.

    Args:
        file_contents: Text contents of the source file.
        file_path: Path to the source file.
        language: Language used to determine splitting rules.
        chunk_size: Maximum chunk size in characters.
        chunk_overlap: Target overlap between consecutive chunks.

    Returns:
        List of documents containing chunk text and source metadata.
    """

    if language.lower() == "python":
        doc_splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language.PYTHON,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True
        )
    elif language.lower() == "markdown":
        doc_splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language.MARKDOWN,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True
        )
    else:
        doc_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True
        )

    metadatas: Dict[str, str] = {"file_path": str(file_path)}

    chunks: List[Document] = doc_splitter.create_documents(
        [file_contents], [metadatas])

    add_end_indices(chunks)

    return chunks


def add_end_indices(chunks: List[Document]) -> None:
    """Add exclusive ending character indices to chunk metadata.

    Calculate each ending index from the starting character
    index and the length of the chunk. Modify the documents
    in place.

    Args:
        chunks: Documents containing text and starting character
            indices in their metadata.

    Returns:
        None
    """

    for chunk in chunks:
        excl_end_index = (
            chunk.metadata["start_index"] + len(chunk.page_content))
        chunk.metadata["excl_end_index"] = excl_end_index
