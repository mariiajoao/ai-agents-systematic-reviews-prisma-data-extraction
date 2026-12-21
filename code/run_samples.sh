#!/usr/bin/env bash
# Generic Docker batch runner. All document and extraction definitions are inputs.
set -euo pipefail

pdf_root="pdfs"
schema_path="extract.json"
requested_model=""
requested_output=""
retrieval_mode="hybrid"
extractor_mode="dual"
fail_fast=0
resume=0
compose_file="docker-compose.yaml"

usage() {
  cat <<'HELP'
Usage: ./run_samples.sh [options]
  --pdf-dir PATH        PDF directory (default: pdfs; searched recursively)
  --schema PATH         Extraction JSON (default: extract.json)
  --model NAME          Override model; omitted uses the schema model
  --output-dir PATH     Output directory; omitted creates a unique run
  --resume              Resume the specified output directory
  --retrieval-mode MODE hybrid, dense_only or lexical_only
  --extractor-mode MODE dual, single_a or single_b
  --fail-fast           Stop after the first failed PDF (default: continue)
  --compose PATH        Compose file (default: docker-compose.yaml)
HELP
}

while (($#)); do
  case "$1" in
    --pdf-dir|--schema|--model|--output-dir|--retrieval-mode|--extractor-mode|--compose)
      (($# >= 2)) || { usage >&2; exit 2; }
      case "$1" in
        --pdf-dir) pdf_root="$2";; --schema) schema_path="$2";;
        --model) requested_model="$2";; --output-dir) requested_output="$2";;
        --retrieval-mode) retrieval_mode="$2";; --extractor-mode) extractor_mode="$2";;
        --compose) compose_file="$2";;
      esac
      shift 2;;
    --resume) resume=1; shift;;
    --fail-fast) fail_fast=1; shift;;
    -h|--help) usage; exit 0;;
    *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2;;
  esac
done
if ((resume)) && [[ -z "$requested_output" ]]; then
  printf '%s\n' '--resume requires --output-dir.' >&2; exit 2
fi

docker compose -f "$compose_file" exec -T \
  -e INGESTION_REQUIRE_NEMOTRON=1 \
  app bash -s -- "$pdf_root" "$schema_path" "$requested_model" "$requested_output" \
  "$retrieval_mode" "$extractor_mode" "$fail_fast" "$resume" <<'INNER'
set -euo pipefail
cd /app
pdf_root="$1"; schema_path="$2"; requested_model="$3"; run_dir="$4"
retrieval_mode="$5"; extractor_mode="$6"; fail_fast="$7"; resume="$8"

[[ -d "$pdf_root" && -f "$schema_path" ]] || { printf 'Missing PDF directory or schema.\n' >&2; exit 2; }
python3 -c 'import json,sys; from agents.models import ExtractionSchema; ExtractionSchema.model_validate(json.load(open(sys.argv[1])))' "$schema_path"
if [[ -z "$run_dir" ]]; then
  run_dir="$(python3 -c 'from datetime import datetime; import uuid; print("outputs_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])')"
fi
if [[ -e "$run_dir" ]] && (( ! resume )); then
  printf 'Output already exists; use --resume explicitly: %s\n' "$run_dir" >&2; exit 2
fi
mkdir -p "$run_dir"
# Serialize a whole batch sharing the same output directory.
exec 9>"$run_dir/.batch.lock"
flock -n 9 || { printf 'Another process is using this output directory.\n' >&2; exit 2; }
attempt_dir="$run_dir/attempts/$(python3 -c 'import uuid; print(uuid.uuid4().hex)')"
mkdir -p "$attempt_dir"
if [[ ! "$schema_path" -ef "$run_dir/schema_used.json" ]]; then
  cp "$schema_path" "$run_dir/schema_used.json"
fi
cp "$run_dir/schema_used.json" "$attempt_dir/schema_used.json"
python3 -m pip freeze > "$run_dir/environment.txt"
python3 -c 'import json,os,sys; from datetime import datetime,timezone; print(json.dumps({"started_at":datetime.now(timezone.utc).isoformat(),"arguments":sys.argv[1:],"environment":{k:v for k,v in os.environ.items() if k.startswith(("OLLAMA_","EXTRACTION_","RAG_","INGESTION_"))}},indent=2))' \
  "$pdf_root" "$schema_path" "$requested_model" "$retrieval_mode" "$extractor_mode" > "$run_dir/run_config.json"

cp "$run_dir/environment.txt" "$run_dir/run_config.json" "$attempt_dir/"

mapfile -d '' pdfs < <(python3 -c 'from pathlib import Path; import sys; [sys.stdout.buffer.write(str(p).encode()+b"\0") for p in sorted(Path(sys.argv[1]).rglob("*")) if p.is_file() and p.suffix.lower()==".pdf"]' "$pdf_root")
((${#pdfs[@]})) || { printf 'No PDFs found.\n' >&2; exit 2; }
failures=0
for pdf in "${pdfs[@]}"; do
  # Relative path hash avoids collisions when different directories use the same name.
  key="$(python3 -c 'from pathlib import Path; import hashlib,sys; p=Path(sys.argv[1]); print(p.stem+"_"+hashlib.sha256(str(p.resolve()).encode()).hexdigest()[:8])' "$pdf")"
  paper_dir="${pdf%.*}"
  output_dir="$run_dir/$key"
  mkdir -p "$output_dir"
  # Persist source identity even if a stage fails before producing final JSON.
  python3 -c 'from pathlib import Path; import hashlib,json,sys; p=Path(sys.argv[1]); f=p.open("rb"); digest=hashlib.file_digest(f,"sha256").hexdigest(); f.close(); print(json.dumps({"paper_id":p.stem,"source_path":str(p.resolve()),"source_sha256":digest,"execution_status":"processing"}))' "$pdf" > "$output_dir/source_document.json"
  status="completed"
  if ! python3 -m ingestion_pipeline.run_ingestion_pipeline "$pdf" 2>&1 | tee "$output_dir/ingestion.log"; then
    status="ingestion_failed"
  elif ! python3 -m rag_pipeline.run_rag_pipeline --paper-dir "$paper_dir" 2>&1 | tee "$output_dir/rag.log"; then
    status="rag_failed"
  else
    args=(--paper-dir "$paper_dir" --schema "$run_dir/schema_used.json" --base-url "${OLLAMA_BASE_URL:-http://ollama:11434}" --retrieval-mode "$retrieval_mode" --extractor-mode "$extractor_mode" --output-dir "$output_dir")
    [[ -z "$requested_model" ]] || args+=(--model "$requested_model")
    if ! python3 -m agents.crew_pipeline "${args[@]}" 2>&1 | tee "$output_dir/extraction.log"; then
      status="extraction_failed"
    elif ! python3 -c 'import json,sys; from backend.app.runtime_contract import extraction_completion; p=json.load(open(sys.argv[1])); s=json.load(open(sys.argv[2])); ok,message=extraction_completion(p,[f["field_name"] for f in s["fields"]]); print(message); sys.exit(0 if ok else 1)' "$output_dir/final_response.json" "$run_dir/schema_used.json"; then
      status="field_failures"
    fi
  fi
  python3 -c 'from pathlib import Path; import json,sys; p=Path(sys.argv[1]); d=json.loads(p.read_text()); d["execution_status"]=sys.argv[2]; t=p.with_suffix(".json.tmp"); t.write_text(json.dumps(d)); t.replace(p)' "$output_dir/source_document.json" "$status"
  python3 -c 'import json,sys; from datetime import datetime,timezone; print(json.dumps({"pdf":sys.argv[1],"output_dir":sys.argv[2],"status":sys.argv[3],"finished_at":datetime.now(timezone.utc).isoformat()}))' "$pdf" "$output_dir" "$status" >> "$run_dir/summary.jsonl"
  if [[ "$status" != "completed" ]]; then
    failures=$((failures + 1))
    (( ! fail_fast )) || break
  fi
done
printf '\nResults: %s; failed documents: %s\n' "$run_dir" "$failures"
((failures == 0))
INNER
