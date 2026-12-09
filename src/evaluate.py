from typing_extensions import Dict
from .loader import load_json
from .models import MinimalSource, RagDatasetAnswered, StudentSearchResults


def evaluate(student_search_results_path: str, dataset_path: str) -> None:
    """Evaluate retrieval performance against a ground-truth dataset.

    Compare retrieved sources with the corresponding ground-truth
    sources using intersection over union (IoU). Calculate and
    display recall at k using an IoU threshold of 0.05.

    Args:
        student_search_results_path: Path to the JSON file containing
            the retrieved sources.
        dataset_path: Path to the answered dataset containing the
            ground-truth sources.

    Raises:
        LoadingError: If the input files cannot be loaded or validated.
        ParseError: If the supplied data is unsuitable for evaluation.
    """

    dataset = load_json(dataset_path, RagDatasetAnswered)
    results = load_json(student_search_results_path, StudentSearchResults)

    relevant_items = 0

    questions_map: Dict[str, int] = {}
    # index question IDs in dataset
    for i, question in enumerate(dataset.rag_questions):
        questions_map[question.question_id] = i

    for result in results.search_results:
        index = questions_map[result.question_id]
        sources = dataset.rag_questions[index].sources[0]
        max_iou = 0.0
        for source in result.retrieved_sources:
            if source.file_path != sources.file_path:
                continue
            else:
                iou = compute_iou(source, sources)
                if iou > max_iou:
                    max_iou = iou
        if max_iou > 0.05:
            relevant_items += 1
    recall = relevant_items / len(dataset.rag_questions) * 100
    print("Evaluation Results\n"
          "=========================================\n"
          f"Recall@{results.k}: {recall:.3f}")


def compute_iou(
        retrieved_source: MinimalSource,
        ground_truth: MinimalSource) -> float:
    """Calculate the intersection over union of two character spans.

    Both spans are assumed to refer to the same source file and
    use exclusive end indices.

    Args:
        retrieved_source: Retrieved source span.
        ground_truth: Expected source span.

    Returns:
        The intersection over union as a value between 0.0 and 1.0,
        assuming valid character spans.
    """

    r_start = retrieved_source.first_character_index
    r_end = retrieved_source.last_character_index
    g_start = ground_truth.first_character_index
    g_end = ground_truth.last_character_index

    begin_intersection = max(r_start, g_start)
    end_intersection = min(r_end, g_end)
    intersection = end_intersection - begin_intersection
    if intersection < 0:
        intersection = 0

    union = ((r_end - r_start) + (g_end - g_start)) - intersection

    return intersection / union if union > 0 else 0.0
