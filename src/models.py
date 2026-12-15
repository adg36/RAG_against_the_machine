import uuid
from pydantic import BaseModel, Field
from typing_extensions import List


class MinimalSource(BaseModel):
    """Represent a source passage within a corpus file.

    Attributes:
        file_path: Path to the source file.
        first_character_index: Inclusive starting character index.
        last_character_index: Exclusive ending character index.
    """

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """Represent a question without a reference answer.

    Attributes:
        question_id: Unique question identifier, generated if not supplied.
        question: Question text.
    """

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Represent a question with a reference answer and supporting sources.

    Attributes:
        sources: Source passages supporting the reference answer.
        answer: Reference answer to the question.
    """

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Represent a dataset of answered or unanswered questions.

    Attributes:
        rag_questions: Questions included in the dataset.
    """

    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class RagDatasetAnswered(BaseModel):
    """Represent a reference dataset used for retrieval evaluation.

    Attributes:
        rag_questions: Questions with reference answers and supporting
            sources.
    """

    rag_questions: List[AnsweredQuestion]


class MinimalSearchResults(BaseModel):
    """Represent the retrieval results for an individual question.

    Attributes:
        question_id: Identifier of the original question.
        question: Original question text.
        retrieved_sources: Source passages returned by the retrieval system.
    """

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Represent retrieval results supplemented with a generated answer.

    Attributes:
        answer: Answer produced by the answer-generation system.
    """

    answer: str


class StudentSearchResults(BaseModel):
    """Represent retrieval results for a dataset of questions.

    Attributes:
        search_results: Retrieval results for individual questions.
        k: Maximum number of sources retrieved per question.
    """

    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Represent retrieval and answer-generation results for a dataset.

    Attributes:
        search_results: Individual question results containing retrieved
            sources and generated answers.
        k: Maximum number of sources retrieved per question.
    """

    search_results: List[MinimalAnswer]
    k: int
