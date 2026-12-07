*This project has been created as part of the 42 curriculum by razevedo.*

# RAG against the machine

## Description

## Instructions

## Storage configuration (42 workstations)

Due to the limited storage quota in the home directory on 42 workstations, installing PyTorch and downloading the Qwen model may result in a `No space left on device` error.

To avoid this issue, the package cache, model cache and virtual environment can be stored in `sgoinfre`.

After cloning the repository, run the following commands from the project root:

```bash
export UV_CACHE_DIR=/sgoinfre/$USER/.cache/uv
export HF_HOME=/sgoinfre/$USER/.cache/huggingface

rm -rf .venv
mkdir -p /sgoinfre/$USER/venvs/rag
ln -s /sgoinfre/$USER/venvs/rag .venv

uv sync
```

This creates a symbolic link from the project's `.venv` to a directory in `sgoinfre`, allowing dependencies to be stored outside the home directory while keeping the standard project structure.

Once the setup is complete, all project commands can be executed normally using `uv run`.

This configuration is only necessary on machines with limited home directory storage. On other machines, running `uv sync` is sufficient.


## Resources
* Libraries
		- Pathlib: https://docs.python.org/3/library/pathlib.html, https://www.tradingcode.net/python/pathlib-path-mkdir-method/, https://www.tradingcode.net/python/pathlib-path-isdir-method/
		- Python Fire: https://google.github.io/python-fire/guide/
		- Langchain
		- tqdm
		- BM25: https://github.com/xhluca/bm25s

* Indexing
https://www.meilisearch.com/blog/rag-indexing

	- Chunking
		- https://community.databricks.com/t5/technical-blog/the-ultimate-guide-to-chunking-strategies-for-rag-applications/ba-p/113089
		- https://reference.langchain.com/
		- https://supermemory.ai/blog/building-code-chunk-ast-aware-code-chunking/

	- Lexical search
		- https://huggingface.co/blog/xhluca/bm25s
		- https://pypi.org/project/bm25s/0.1.5/

* Progress bars
	- https://www.youtube.com/watch?v=LurXhBQHwHM - tqdm

* Tokenizer
	- https://www.w3schools.com/python/
	- https://regexr.com/
	- https://stackoverflow.com/questions/10182664/check-for-camel-case-in-python
	- https://www.geeksforgeeks.org/python/python-split-camelcase-string-to-individual-strings/

* Answer
	- https://docs.astral.sh/uv/guides/integration/pytorch/
	- https://huggingface.co/Qwen/Qwen3-0.6B
	- https://neurlcreators.substack.com/p/llms-you-can-run-on-your-cpu-without


### System architecture

### Chunking strategy
* Recursive chunking with LangChain

### Retrieval method

### Performance analysis

### Design decisions

### Challenges faced

### Example usage
