import pytest
from src.tokenizer import tokenize

@pytest.mark.parametrize("s, expected", [
    ("Hello world", ["hello", "world"]),
    ("get_file_path", ["get_file_path", "get", "file", "path"]),
    ("getFilePath", ["getfilepath", "get", "file", "path"]),
    ("HTTPResponse", ["httpresponse", "http", "response"]),
    ("vllm.config", ["vllm.config", "vllm", "config"]),
    ("max-chunk-size", ["max-chunk-size", "max", "chunk", "size"]),
    ("vllm.HybridKVCacheCoordinator", [
        "vllm.hybridkvcachecoordinator", "vllm", "hybridkvcachecoordinator",
        "hybrid", "kv", "cache", "coordinator"]),
    ("FP8", ["fp8"]),
    ("hello hello", ["hello", "hello"]),
    ("", []),
    ("!?", []),
    ("___", []),
    ("Olá mundo", ["olá", "mundo"])
])
def test_tokenize(s, expected):
    assert tokenize(s) == expected

