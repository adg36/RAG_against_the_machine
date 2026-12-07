from src.models import RagDataset
from src.loader import load_json

path = "data/datasets_public/public/UnansweredQuestions/dataset_code_public.json"

load_json(path, RagDataset)
