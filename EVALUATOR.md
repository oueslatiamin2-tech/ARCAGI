# Evaluator

The evaluator has two components:

1. **Evaluation script** (problem-specific): lives in the spec folder (e.g., `specifications/ECC/evaluation/no_graph.py`) and defines how LLM-generated functions are evaluated.

2. **`evaluator.py`** (problem-agnostic): parses LLM-generated output, integrates it into the evaluation script, executes in a fork-based sandbox, and forwards the output of the evaluation script (and the evaluated function) to the programs database via RabbitMQ.

To use DistributedFunSearch for a new problem, you only write an evaluation script.

## Writing your own evaluation script

Your evaluation script needs two key functions, both configured in `config.py`:

1. **Entry point** (`function_to_run`, default: `"evaluate"`): the function the evaluator calls once per problem instance in a sandboxed environment. It can call any helper functions or classes in the script, and must call the evolved function.
2. **Evolved function** (`function_to_evolve`, e.g., `"priority"` in ECC): the function whose body the LLM generates. Must be a top-level function, not a method inside a class.

**Input**: a dict describing a single problem instance, e.g. `{"n": 7, "s": 1, "q": 2, "type": "del"}` for deletion-correcting codes where n is code length, s is the number of deletions to correct, q is the alphabet size, and type selects the neighbor check (`"del"` for deletions, `"ids"` for insertion/deletion/substitution). For graph-based eval scripts, include `"graph_dir"` pointing to the precomputed graph directory.

**Output**: a dict with `"score"` (float, required) and optionally `"metadata"` (dict). The score is the fitness on a single problem instance, where larger is better. Scores are later aggregated across problem instances to determine the final fitness of the generated function, which determines how likely it is to be sampled as a few-shot example for the LLM. The aggregation mode is configured in `ProgramsDatabaseConfig` (e.g., `last` uses only the largest problem instance). The metadata dict can capture any other output from the evaluation script that might be helpful to include in the prompt with the generated function (e.g., the entire codebook constructed by a priority function). For small data, include it directly in the metadata dict. For large outputs, you can also write them to the output directory (see "File output" below) and include the file path in metadata. 

If `result["metadata"]` contains a `"hash"` key, the evaluator uses it for deduplication; if not, deduplication is skipped. The hash computation must be implemented in the evaluation script inside `evaluate()` (the sandbox entry point). Each input produces its own hash, and the evaluator combines all per-input hashes (sorted by score key, joined, then SHA256'd) into one deterministic hash per candidate.

### Defining problem instances

In `config.py` you specify a list of problem instances under `inputs`, where each entry is a dict defining one problem instance. This list is loaded at startup and for each LLM-generated candidate, `evaluator.py` evaluates the function on all problem instances in parallel (parallelism controlled by `max_workers` in config).

### Preloading resources

If your evaluation needs data loaded from disk (e.g., precomputed graphs), define a `preload(inputs)` function in your eval script. The evaluator calls it once at startup in the parent process, before any evaluations. The data is stored in module-level dicts and then inherited by all fork children via copy-on-write, so each evaluation has no reload cost.

**Lazy submodule loading**: Some packages (e.g., `numpy.random`, `scipy.stats`) lazy-load `.so` files on first use. Fork children run with memory limits (`RLIMIT_AS`), which causes these `mmap()` calls to fail. To avoid this, force-load them in your `preload()` function (e.g., `np.random.rand(1)`).

For example evaluation scripts, see `specifications/ECC/evaluation/` (three variants: `no_graph.py`, `graph.py`, `graph_fastgraph.py`). 

## How evaluation works

### Two modes: process or Docker

Evaluators can run as **regular processes** (default, `use_docker: False`) or inside **Docker containers** (`use_docker: True`). Both modes use the same fork-based sandbox: each evaluation runs in a forked child process with memory limits and a timeout. If it crashes, hangs, or exceeds the memory limit, only the child is killed and the parent evaluator continues.

**Process mode** (default): `__main__.py` spawns each evaluator as a separate OS process via Python's `multiprocessing`. Each evaluator is its own process with its own memory, connected to the main process only through RabbitMQ. Inside each evaluator process, the fork-based sandbox then forks per-evaluation children.

**Docker mode**: instead of spawning processes, `__main__.py` builds a Docker image and creates a Docker Swarm service with N replicas. Each replica is a container running `python -m disfun.evaluator`, which is the same evaluator code as process mode. Containers run with `--network host` since evaluators only communicate with RabbitMQ (on the main node or a known host), not with each other. The evaluation environment is defined by an optional `requirements.txt` and/or `Dockerfile` in the spec folder (see "Container environment" below). Docker adds a read-only filesystem so LLM-generated code cannot write files on the host. To add evaluators from another node, that node joins the existing Swarm (`docker swarm join`) and the main process scales the service (`docker service scale`).

### Container environment

The spec folder can optionally include a `Dockerfile` and/or a `requirements.txt` to define the evaluation environment. Both are optional:

- **Neither file**: the default base image  (`src/disfun/docker/Dockerfile.eval-base`) is used. Works for problems that only need the Python standard library.
- **`requirements.txt` only**: pip packages are installed on top of the default base image (e.g., `numpy`, `networkx`).
- **`Dockerfile`**: layered on top of the base image, for when you need system packages (`apt-get`), C++ compilation, or other build steps. The builder strips any `FROM` lines (the base is provided automatically).

The base image (`src/disfun/docker/Dockerfile.eval-base`) includes Python and the evaluator infrastructure files (evaluator.py, sandbox.py, code_manipulation.py). It is problem-independent and built once. The spec's `Dockerfile` and `requirements.txt` are layered on top for problem-specific dependencies. The project root is used as the Docker build context, so the spec Dockerfile can reference any project file (e.g., `COPY src/disfun/utils/fast_graph.py ...`).

For a complete example, see `specifications/ECC/`:
- `requirements.txt`: pip packages (`numpy`, `networkx`, `python-Levenshtein`)
- `Dockerfile`: system packages (`g++`, `liblmdb-dev`) and C++ fast_graph compilation

At startup, `__main__.py` builds the base image, then layers the spec's `Dockerfile` (if present), installs `requirements.txt` (if present), and copies in the evaluation script. Everything is included in the final image so it is self-contained and portable across Swarm nodes.

### File output

If your eval script needs to write files (e.g., large solution artifacts), you can configure `output_dir` in `config.py`. This directory is mounted as the only writable volume in each Docker container and must be accessible to the main process.

Since a single container evaluates many candidates sequentially and multiple containers run in parallel, `evaluator.py` creates a unique subdirectory inside `output_dir` for each candidate. The full path is then appended to the input dictionary with key `"output_dir"` that your evaluation script can access and write files to.

### At startup

When an evaluator starts (whether as a spawned process or a Docker container), it parses the evaluation script via AST into a template `Program` object, loads the `inputs` list from config, and connects to RabbitMQ to start consuming from the `evaluator_queue`. The base of the evaluation script (imports, helpers, classes) is compiled once and cached in memory. Only the evolved function is recompiled for each new candidate.

If the eval script defines a `preload(inputs)` function, it is called once at startup in the parent process. This is how graph-based eval scripts load all precomputed graphs into memory before any evaluations. Fork children inherit the preloaded data via copy-on-write, so each evaluation has zero graph reload cost.

### For each generated function

When a new LLM-generated candidate arrives from the queue, `evaluator.py` calls `sample_to_program()` from `code_manipulation.py`, which parses the LLM output (extracting code from `<code>` tags, markdown fences, or raw text) and replaces the evolved function's body in the template with the new code. The result is then compiled. The base namespace is reused from cache, so only the evolved function is recompiled.

Each problem instance is then submitted to the ThreadPoolExecutor. Each worker thread forks a child process that inherits the compiled namespace via copy-on-write, sets a memory limit, and calls `evaluate(input_dict)`. The child communicates the result back to the parent via an OS pipe as JSON, then exits. The parent reads the result with a timeout, extracts the score and metadata, and collects scores across all problem instances. The results (scores, metadata, and any hash values) are then published to the `database_queue`, where the program database handles deduplication.

### Problem-independent dependencies

The evaluator core requires only `aio_pika` (RabbitMQ consume/publish) as an external package, plus three files from the main codebase: `evaluator.py` (consumer loop, message orchestration, ThreadPoolExecutor), `sandbox.py` (fork/pipe, memory limits, timeout, compilation caching), and `code_manipulation.py` (AST parsing, Program/Function dataclasses, LLM output parsing). Everything else is Python stdlib. Problem-specific dependencies (numpy, scipy, etc.) come from the spec folder's `requirements.txt` and are installed into the Docker image at build time.

## Debugging

Enable `debug_samples=True` to save per-evaluation debug files under `log_dir/debug_samples/`, organized by outcome (`success/`, `eval_failure/`, `parse_failure/`):
- `0_prompt.txt`: prompt sent to LLM
- `1_raw_llm_output.txt`: exact LLM generation
- `2_parsed_body.py`: extracted function body after parsing
- `3_eval_results.txt`: per-input scores or error messages

This is useful when setting up a new problem. For example, if `eval_failure/` is has import errors, the LLM is generating code that requires packages not available in the Docker container and you may need to add additional packages to `requirements.txt`). If `parse_failure/`, the LLM output may not be formatted in a way the parser can extract (tweak the prompt so the LLM wraps code in `<code>` tags or markdown fences). If most failures in `3_eval_results.txt` are timeouts, you can consider increasing evaluator `timeout` in config.
