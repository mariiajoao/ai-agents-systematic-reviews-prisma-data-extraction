# Running the extraction system

Run the commands below from this `code/` directory. From the repository root, enter it with `cd code`. The Python packages are imported as `agents`, `evaluation`, `ingestion_pipeline`, `rag_pipeline`, `llms` and `backend`, without a `code.` prefix.

## Requirements

The provided Compose configurations use Docker Compose and the NVIDIA container runtime. They expect a compatible NVIDIA GPU, drivers and NVIDIA Container Toolkit. Python 3.12.3 is supplied by the pipeline/backend Dockerfiles; the frontend Dockerfile builds with Node 20.

Building the images downloads Python dependencies, BGE embeddings and the Nemotron package/weights. Ollama language and visual models are downloaded separately. Internet access, sufficient disk space and GPU memory for the chosen models are required. Dependency and model licences apply separately.

`requirements.txt` retains the source project's pinned direct dependencies. It is not a full historical transitive environment lock. The default Ollama image is mutable; a new installation is not guaranteed to match a recorded experiment. Use the model identities and configuration saved with the relevant experiment when reproducing that condition.

## Automated checks

The evaluation tests operate on temporary synthetic fixtures and do not call Ollama:

```sh
python3 -B -m unittest discover -s tests -p 'test_evaluation_*.py'
```

For the frontend, using Node and npm on the host:

```sh
cd frontend
npm ci
npm test
npm run build
cd ..
```

The five frontend tests exercise the extraction-schema utilities. The Python suite checks evaluation preparation, reference import, scoring, retrieval metrics and experiment controls. These are software checks, not a replay of the scientific extraction evaluation or a complete backend integration test.

## CLI workflow

Start the CLI configuration:

```sh
docker compose -f docker-compose.yaml up -d --build
docker compose -f docker-compose.yaml exec -T ollama ollama pull qwen3:30b
docker compose -f docker-compose.yaml exec -T ollama ollama pull qwen3-vl:30b
```

Obtain the source PDFs separately and place the selected documents under `pdfs/local/`. Run the saved nine-field schema, or supply your own schema:

```sh
./run_samples.sh --pdf-dir pdfs/local --schema extract.json --model qwen3:30b
```

The runner creates a new `outputs_*` directory unless `--output-dir` is supplied. Existing output directories require an explicit `--resume`. The script saves source identities, execution records, outputs and logs. Inspect failures and review the evidence before using extracted values.

`run.sh` retains the original two-article repetition commands for samples 18 and 22. It requires the named source PDFs and is not the general first-run command. For a selected PDF and the manual grading protocol, see [evaluation/GUIAO_AVALIACAO.md](evaluation/GUIAO_AVALIACAO.md).

## Web interface

Use the site configuration to start the backend, frontend and Ollama:

```sh
docker compose -f docker-compose.site.yaml up -d --build
docker compose -f docker-compose.site.yaml exec -T ollama ollama pull qwen3:30b
docker compose -f docker-compose.site.yaml exec -T ollama ollama pull qwen3-vl:30b
```

Open <http://localhost:8080>. Create a project, configure the schema, upload the PDFs and start a run. Select `qwen3:30b` to use the main evaluation's textual model; the original interface default is `qwen2.5:14b`. Download a different selected model before using it. The visual fallback defaults to `qwen3-vl:30b`.

The site stores its application database and project data in `data/`. The CLI and site configurations share a named Ollama volume/network; use the intended configuration consistently. To stop the selected deployment without deleting its volumes, use the corresponding Compose file:

```sh
docker compose -f docker-compose.site.yaml down
```

