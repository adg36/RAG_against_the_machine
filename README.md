*This project has been created as part of the 42 curriculum by razevedo.*

# RAG against the machine

## Description

RAG against the machine is a Retrieval-Augmented Generation (RAG) system designed to answer technical questions about version 0.10.1 of vLLM, using its source code and documentation as a knowledge base.

Rather than relying exclusively on the knowledge acquired by a language model during training, a RAG system retrieves relevant information from an external corpus and supplies it to the model as context for answer generation.

This implementation covers the main stages of a RAG pipeline:

- Corpus ingestion and chunking.
- Tokenization and lexical indexing.
- Retrieval of relevant source passages.
- Context construction and prompt augmentation.
- Natural-language answer generation.
- Retrieval performance evaluation.

The system uses BM25 for lexical retrieval and Qwen3-0.6B for local, CPU-based answer generation. Pydantic models are used to validate and structure the data exchanged between the different stages of the pipeline.

The application provides a command-line interface through Python Fire, supporting both individual queries and batch processing of question datasets, and tqdm progress bars for long-running operations.

## Instructions

### Requirements

- Python
- uv
- Internet connection for the initial installation of dependencies and download of the language model.
- Sufficient disk space for the source corpus, generated index, Python dependencies and model weights.

A GPU is not required. The project uses a CPU-only version of PyTorch and performs model inference locally.

### Installation

Clone the repository and navigate to the project root.

Install the project dependencies:

```bash
uv sync
```

When working on a 42 workstation, follow the storage configuration instructions below before installing the dependencies.

### Corpus and dataset preparation

The source corpus and evaluation datasets are not included in the Git repository and must be installed separately before running the application.

The expected directory structure is:

```text
data/
├── raw/
│   └── vllm-0.10.1/
├── datasets_public/
│   └── public/
│       ├── AnsweredQuestions/
│       │   ├── dataset_code_public.json
│       │   └── dataset_docs_public.json
│       └── UnansweredQuestions/
│           ├── dataset_code_public.json
│           └── dataset_docs_public.json
├── processed/
└── output/
```

The `processed` and output directories are created as required by the application.

Download the corpus (vllm-0.10.1.zip) and the public datasets (datasets_public.zip) from 42 Intra and save them according to the directory structure above.

### Available commands

All commands must be executed from the project root.

#### Build the index

```bash
uv run python -m src index --max_chunk_size 2000
```

Discover the supported files in the corpus, split them into chunks, tokenize their contents and build a persistent BM25 index.

The maximum chunk size is expressed in characters and must not exceed 2000.

The generated index and associated source metadata are saved under `data/processed/`.

Indexing must be performed before running retrieval commands.

#### Search for relevant sources

```bash
uv run python -m src search "How to configure the OpenAI server?" --k 5
```

Retrieve up to `k` relevant source passages for the supplied query.

The results identify the original source files and the character offsets delimiting each passage.

#### Search a dataset

```bash
uv run python -m src search_dataset \
    --dataset_path data/datasets_public/public/UnansweredQuestions/dataset_docs_public.json \
    --k 5 \
    --save_directory data/output/search_results/UnansweredQuestions
```

Perform retrieval for every question in a dataset and save the results as a structured JSON file.

The index is loaded once and reused for all questions.

The output file retains the name of the input dataset.

#### Generate an answer

```bash
uv run python -m src answer "How to configure the OpenAI server?" --k 5
```

Retrieve relevant sources, construct an augmented prompt and generate an answer using Qwen3-0.6B.

The model is downloaded automatically during its first use if it is not already available in the local Hugging Face cache.

Subsequent executions reuse the cached model files.

#### Generate answers for a dataset

```bash
uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results_and_answer/AnsweredQuestions
```

Generate answers using previously saved retrieval results.

This command does not perform retrieval again. It reconstructs the source passages using the file paths and character offsets stored in the input JSON file.

The language model is initialized once and reused for all questions in the dataset.

The generated answers are saved together with the original retrieval results.

#### Evaluate retrieval performance

```bash
uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --dataset_path data/datasets_public/public/AnsweredQuestions/dataset_docs_public.json
```

Compare the retrieved source passages against the reference sources provided in an answered dataset.

The evaluation measures recall using character-span Intersection over Union (IoU).

### Official evaluation tool

To evaluate retrieval using Moulinette, download moulinette.zip from 42 Intra, rename the executable `moulinette-ubuntu` or `moulinette-fedora` as `moulinette` first, save the renamed executable in the project root and run the following command:

```bash
./moulinette evaluate_student_search_results \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    data/datasets_public/public/AnsweredQuestions/dataset_docs_public.json \
    --k 5 \
    --max_context_length 2000
```

The same procedure can be applied to the code dataset by replacing `dataset_docs_public.json` with `dataset_code_public.json`.

### Code quality and testing

Run the linting and static type-checking tools:

```bash
make lint
```

The project uses flake8 for style checking and mypy for static type checking.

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

The exported environment variables apply to the current shell session. They must be set again when opening a new terminal unless they have been added to the shell configuration file.

This configuration is only necessary on machines with limited home directory storage. On other machines, running `uv sync` is sufficient.

## Resources


### Use of artificial intelligence

AI was used primarily as a learning and development support tool throughout the project, particularly for:

- Understanding unfamiliar Python libraries and their interfaces.
- Exploring architectural alternatives and implementation strategies.
- Understanding regular expressions, tokenization and retrieval algorithms.
- Debugging runtime errors and static typing issues.
- Reviewing code structure, exception handling and edge cases.
- Preparing unit tests and documentation.
- Understanding language model configuration, token budgets and CPU inference.

The application code was written by the author. AI assistance was deliberately requested in the form of guiding questions, hints and explanations rather than complete implementations, allowing the author to develop solutions independently.

AI-generated content was used primarily for unit tests and documentation. The development process focused on understanding the underlying mechanisms, making informed design decisions and evaluating their consequences through experimentation.

## System architecture

The application is divided into three main pipelines: indexing, retrieval and answer generation. A separate evaluation pipeline measures retrieval performance against reference datasets.

### Indexing pipeline

```text
Source corpus
      |
      v
File discovery
      |
      v
Language-aware chunking
      |
      v
Custom tokenization
      |
      v
BM25 indexing
      |
      v
Persistent index and source metadata
```

### Retrieval pipeline

```text
User query / Question dataset
      |
      v
Query tokenization
      |
      v
BM25 relevance scoring
      |
      v
Top-k source passages
      |
      v
Search results
```

### Answer-generation pipeline

```text
Question + Retrieved source metadata
      |
      v
Source passage reconstruction
      |
      v
Context construction
      |
      v
Prompt construction
      |
      v
Token budget validation
      |
      v
Qwen3-0.6B
      |
      v
Output cleaning
      |
      v
Generated answer
```

The retrieval and generation stages are deliberately separated. This makes it possible to evaluate retrieval independently, reuse previously generated search results and generate answers without rebuilding or reloading the index unnecessarily.

The main application logic is organized into separate modules:

| Module | Responsibility |
|---|---|
| `__main__.py` | Command-line interface and application error handling |
| `index.py` | Corpus ingestion and index construction |
| `chunk.py` | Document chunking and character offset calculation |
| `tokenizer.py` | Custom lexical tokenization |
| `search.py` | Individual and dataset retrieval commands |
| `retrieve.py` | Shared source retrieval logic |
| `answer.py` | Context construction and answer generation |
| `evaluate.py` | Retrieval performance evaluation |
| `loader.py` | Resource loading and JSON validation |
| `models.py` | Pydantic data models |
| `arg_validation.py` | Command-line argument validation |
| `exceptions.py` | Application-specific exception classes |

## Chunking strategy

The corpus contains both natural-language documentation and Python source code. Applying the same splitting rules to both types of content may result in chunks that unnecessarily interrupt logical or syntactic structures.

The project therefore uses the `RecursiveCharacterTextSplitter` provided by LangChain, with language-specific separator configurations.

Python files are processed using Python-aware separators, while Markdown files are processed using Markdown-aware separators. Plain-text files use the default recursive splitting strategy.

Recursive splitting attempts to divide documents using larger structural boundaries first, progressively falling back to smaller separators when necessary to respect the maximum chunk size.

The maximum chunk size is configurable through the command-line interface, with an upper limit of 2000 characters.

A small overlap is introduced between consecutive chunks to reduce the risk of losing relevant information at chunk boundaries. The overlap is calculated as the smaller of 15 characters and one sixth of the maximum chunk size.

Each chunk is associated with:

- Its original file path.
- Its inclusive starting character index.
- Its exclusive ending character index.

These offsets allow the original passage to be reconstructed directly from the source file.

The chunking strategy is language-aware but does not perform full syntactic parsing or Abstract Syntax Tree (AST) analysis. Consequently, chunks are not guaranteed to correspond to complete functions, classes or other semantic units.

## Retrieval method

### BM25

The project uses BM25 (Best Matching 25), a lexical ranking algorithm that estimates the relevance of documents to a query based on term frequency, inverse document frequency and document length normalization.

BM25 was selected because it is computationally efficient and particularly suitable for technical corpora containing distinctive identifiers, configuration parameters, class names and function names.

The implementation uses the BM25S library, which provides efficient sparse-matrix-based indexing and retrieval.

The index is persisted to disk so that it does not need to be rebuilt for every query.

### Custom tokenizer

A custom tokenizer was implemented to account for the specific characteristics of technical documentation and source code.

In addition to extracting ordinary words, the tokenizer processes compound identifiers containing underscores, hyphens, dots and CamelCase patterns.

For example, an identifier such as `get_model_config` can be indexed both as a complete identifier and through its individual components.

This allows queries containing natural-language descriptions to match technical identifiers more effectively, while preserving the original identifier for exact lexical matches.

Tokens are normalized to lowercase.

The same tokenization strategy is applied to both the corpus and incoming queries.

### Source retrieval

BM25 assigns relevance scores to indexed chunks and returns the highest-ranking results for a given query.

Rather than storing duplicate copies of all source passages in the persisted corpus metadata, the implementation stores their file paths and character offsets.

The original text is reconstructed only when required for answer generation.

This reduces duplication of source text in the persisted data, but requires the original corpus to remain available and unchanged after indexing.

## Answer generation

The answer-generation stage uses Qwen3-0.6B through the Hugging Face Transformers text-generation pipeline.

The model runs locally on the CPU, using automatic data type selection.

The prompt contains:

- Instructions requiring a concise answer in English.
- Numbered source passages retrieved from the corpus.
- The original question.
- Instructions to acknowledge insufficient supporting information.

The model's non-thinking mode is requested through the `/no_think` directive. Any remaining complete thinking blocks are removed from the generated output.

### Token budget management

The application uses a context-window budget of 32768 tokens and reserves up to 256 tokens for answer generation.

Before inference, the complete prompt is tokenized using the model's tokenizer and chat template.

If the prompt exceeds the available input budget, the lowest-ranking source passages are progressively removed until the prompt fits.

If no source passages are available, or if none can fit within the available token budget, the application returns an explanatory message instead of generating an unsupported answer.

The original retrieval results are preserved in the output, even when only a subset of the retrieved passages can be included in the generation prompt.

## Performance analysis

### Retrieval evaluation

Retrieval performance is measured by comparing the character spans of retrieved passages with those of the reference passages supplied in the answered datasets.

Intersection over Union (IoU) is calculated as:

```text
IoU = Length of intersection / Length of union
```

Only passages originating from the same source file are compared.

A question is considered successfully retrieved if at least one of its retrieved passages overlaps a reference passage with an IoU greater than 0.05.

The recall score is calculated as the proportion of questions for which a successful retrieval was obtained.

The implementation calculates IoU directly from the character offsets, avoiding the creation of sets containing every character position. This allows each span comparison to be performed in constant time and space.

### Public dataset results

The following results were obtained using a maximum chunk size of 2000 characters and lexical BM25 retrieval.

| Metric | Documentation | Code |
|---|---:|---:|
| Number of questions | 100 | 99 |
| Recall@1 | 57.0% | 40.4% |
| Recall@3 | 75.0% | 59.6% |
| Recall@5 | 83.0% | 67.7% |
| Required recall@5 | 80.0% | 50.0% |

Both mandatory recall thresholds were exceeded.

The results obtained using the project's evaluation command matched those produced by the official evaluation tool for recall@5.

### Corpus and index size

The vLLM corpus used during development contained approximately 1941 supported files, including 1763 Python files and 178 Markdown files.

Different maximum chunk sizes were tested during development.

| Maximum chunk size | Number of chunks |
|---|---:|
| 500 characters | 58150 |
| 2000 characters | 14406 |

Larger chunks reduce the number of indexed documents and preserve more surrounding context. Smaller chunks provide finer retrieval granularity but may separate relevant information from its surrounding context.

### Execution performance

Benchmarks were conducted on a workstation with the following specifications:

	- CPU: Intel® Core™ i5-6600 (4 cores)
	- RAM: 16.0 GiB
	- Operating system: Ubuntu 26.04.1 LTS

Benchmark configuration:

	- Maximum chunk size: 2000 characters
	- Retrieval depth (k): 5
	- Dataset size: 100 questions

Indexing: ~9 s
Individual retrieval: ~4.1 s
Dataset retrieval: ~4.2 s
Answer generation (single query): approx. 34-48 seconds in the tested runs

All measurements represent wall-clock execution time for complete CLI commands, including application startup and resource loading. The language model was already available in the local cache.

CPU-based language model inference is the main performance bottleneck. During batch processing, the index and language model are each initialized only once for their respective processing stages.

### Evaluation limitations

The public dataset scores provide a useful benchmark but do not guarantee equivalent performance on unseen questions.

Furthermore, character-span overlap measures whether retrieval identifies the expected source passage, rather than whether the retrieved information is sufficient to answer the question.

A correct answer may sometimes be generated from an alternative passage that does not overlap the reference source. Conversely, retrieving the expected passage does not guarantee that the language model will interpret it correctly.

Retrieval quality and answer-generation quality must therefore be assessed separately.

## Design decisions

### Separation of retrieval and generation

Retrieval and answer generation are implemented as independent stages.

This allows the retrieval algorithm to be evaluated without running the language model and enables previously generated search results to be reused.

It also facilitates experimentation with alternative retrieval methods without requiring changes to the generation pipeline.

### Character offsets instead of duplicated source text

The persisted corpus metadata stores source file paths and character offsets rather than duplicate copies of the original passages.

Exclusive ending indices were selected to remain consistent with Python's slicing conventions.

The original source text is reconstructed when building the generation context.

### Lexical retrieval as a baseline

BM25 provides a relatively lightweight retrieval method that does not require an additional neural model or GPU resources.

Its effectiveness for exact technical terminology makes it a suitable baseline for a source-code and documentation corpus.

However, lexical retrieval may struggle with synonyms, paraphrases and queries that use different terminology from the indexed documents.

### Structured data with Pydantic

Pydantic models define the structure of datasets, source metadata, retrieval results and generated answers.

JSON files are validated when loaded and serialized using the corresponding models when saved.

An additional model containing exclusively answered questions is used during evaluation, ensuring that reference answers and sources are available.

### Local CPU inference

The project is designed to run on ordinary workstations without requiring dedicated GPU hardware or external inference services.

Qwen3-0.6B was selected as the language model in accordance with the project requirements.

A CPU-only PyTorch installation avoids downloading unnecessary CUDA dependencies.

### Error handling

Application-specific exceptions are used to distinguish expected failures involving invalid arguments, unavailable resources and other application errors.

These exceptions are handled centrally at the command-line interface, where error messages are written to standard error and the program terminates with a nonzero exit status.

Unexpected programming errors are not indiscriminately suppressed.

An inability to answer an individual question due to insufficient sources is treated as a valid application outcome rather than a fatal error, allowing batch processing to continue.

## Challenges faced

### Tokenization of technical identifiers

Technical identifiers do not always correspond to ordinary natural-language words.

A custom tokenizer was developed to preserve complete identifiers while also extracting their individual components.

One challenge involved recursively processing compound tokens without repeatedly appending identical tokens to the collection being processed.

This was addressed by ensuring that newly generated component tokens were nonempty and strictly shorter than their parent token.

Changes to the tokenizer were evaluated empirically against the public datasets. A modification that improved the linguistic completeness of CamelCase splitting was reverted because it reduced measured documentation recall.

This demonstrated that apparently more comprehensive tokenization does not necessarily lead to better retrieval performance.

### Accurate character offsets

The evaluation mechanism depends on the accuracy of source character offsets.

The chunking process therefore preserves the starting position of each passage and calculates its exclusive ending position from the passage length.

Source reconstruction uses the same text encoding and character-based indexing conventions as corpus ingestion.

Additional validation prevents invalid or out-of-range offsets from silently producing incorrect passages through Python's permissive slicing behaviour.

### Context-window management

The number of characters in a passage does not directly correspond to the number of tokens consumed by the language model.

The complete augmented prompt must therefore be tokenized before generation to determine whether it fits within the available context budget.

A context-reduction mechanism was implemented to remove lower-ranking passages when necessary, while avoiding repeated retrieval operations.

### Language model limitations

Qwen3-0.6B is a relatively small language model. Although it can generate useful answers from retrieved technical passages, its ability to interpret complex code and distinguish between closely related concepts is limited.

During development, generated answers occasionally omitted relevant details, focused on a different interpretation of an ambiguous question or included unsupported information.

Prompt instructions were refined to encourage concise, source-grounded answers and explicit acknowledgement of insufficient context.

### CPU inference performance

Language model inference is significantly more computationally expensive than lexical retrieval.

Generation speed varies considerably depending on the available hardware.

The implementation limits the maximum number of generated tokens, requests non-thinking mode and reuses the initialized model during batch processing to avoid unnecessary computational overhead.

### Storage limitations on 42 workstations

Installing PyTorch and downloading model weights exceeded the available home directory storage quota on some 42 workstations.

This was resolved by using CPU-only PyTorch dependencies and relocating the package cache, model cache and virtual environment to `sgoinfre`.

### Static typing and external libraries

Some external library interfaces expose broad return types that cannot be narrowed automatically by mypy, even when specific arguments determine the expected runtime behaviour.

These situations required additional type checks, explicit annotations and limited typing suppressions where the expected runtime behaviour was established.

## Example usage

The following example illustrates a complete retrieval and answer-generation workflow.

First, build the index:

```bash
uv run python -m src index --max_chunk_size 2000
```

Retrieve relevant passages:

```bash
uv run python -m src search \
    "What activation formats does the fused batched MoE layer return in vLLM?" \
    --k 5
```

Generate an answer:

```bash
uv run python -m src answer \
    "What activation formats does the fused batched MoE layer return in vLLM?" \
    --k 5
```

An example of an answer generated during development:

```text
The fused batched MoE layer returns BatchedExperts activation formats in vLLM.
```

The same pipeline can be applied to complete datasets using `search_dataset` and `answer_dataset`.

Retrieval performance can then be measured using the `evaluate` command or the official evaluation tool.
