#!/usr/bin/env bash
set -euo pipefail
scripts_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$scripts_dir/../.."
source "$scripts_dir/config.sh"
stage="$1"; shift
resume=(); dry=(); left=""; right=""; extra=(); query_override="${QUERIES:-}"
usage() {
  cat <<'HELP'
Usage: SCRIPT [--pdf PATH] [--work PATH] [--schema PATH] [--gold PATH]
  [--mapping PATH] [--reference-source PATH] [--model NAME] [--label NAME]
  [--compose PATH] [--base-url URL] [--queries PATH] [--resume] [--dry-run]
For model comparison: --left LABEL --right LABEL
For offline aggregation: -- [SCORE_DIRECTORY ...]
Paths must be relative to the repository and visible inside /app.
HELP
}
while (($#)); do
  case "$1" in
    --pdf|--work|--schema|--gold|--mapping|--reference-source|--model|--label|--compose|--base-url|--queries|--left|--right)
      (($# >= 2)) || { usage >&2; exit 2; }
      case "$1" in
        --pdf) PDF="$2";; --work) WORK="$2";; --schema) SCHEMA="$2";;
        --gold) GOLD="$2";; --mapping) MAPPING="$2";; --reference-source) REFERENCE_SOURCE="$2";;
        --model) MODEL="$2";; --label) LABEL="$2";; --compose) COMPOSE="$2";;
        --base-url) BASE_URL="$2";; --left) left="$2";; --right) right="$2";;
        --queries) query_override="$2";;
      esac; shift 2;;
    --resume) resume=(--resume); shift;;
    --dry-run) dry=(--dry-run); shift;;
    -h|--help) usage; exit 0;;
    --) shift; extra=("$@"); break;;
    *) printf 'Unknown option: %s\n' "$1" >&2; exit 2;;
  esac
done
for value in "$LABEL" "$left" "$right"; do
  [[ -z "$value" || "$value" =~ ^[a-zA-Z0-9_-]+$ ]] || { printf 'Labels must contain letters, numbers, _ or -.\n' >&2; exit 2; }
done
if ((${#dry[@]})); then
  case "$stage" in single_a|dual|dual_no_recovery|ingestion) ;; *) printf '%s\n' '--dry-run applies to extraction experiments and ingestion only.' >&2; exit 2;; esac
fi
if ((${#resume[@]})); then
  case "$stage" in reference|single_a|dual|dual_no_recovery) ;; *) printf '%s\n' '--resume applies to the reference and extraction runs only.' >&2; exit 2;; esac
fi
if [[ -z "$WORK" && -n "$PDF" ]]; then
  name="${PDF##*/}"; WORK="evaluation_workspace/${name%.*}"
fi
app() { docker compose -f "$COMPOSE" exec -T -w /app -e INGESTION_REQUIRE_NEMOTRON=1 app "$@"; }
evaluate() { app python3 -m evaluation "$@"; }
if [[ "$stage" == setup ]]; then
  python3 -m unittest discover -s tests -p 'test_evaluation_*.py'
  docker compose -f "$COMPOSE" up -d --build
  docker compose -f "$COMPOSE" exec -T ollama ollama list
  exit
fi
[[ -n "$WORK" && "$WORK" != /* && "$WORK" != *../* && "$WORK" != .. ]] || { printf 'Provide a repository-relative --work or --pdf.\n' >&2; exit 2; }
manifest="$WORK/dataset/manifest.json"; gold="$WORK/dataset/gold_reference.csv"; queries="$WORK/queries"
model_args=(); [[ -z "$MODEL" ]] || model_args=(--model "$MODEL")
resolve_model() {
  selector=(--work "$WORK" "${model_args[@]}")
  [[ -z "$LABEL" ]] || selector+=(--label "$LABEL")
  model_run="$(python3 -m evaluation.model_runs "${selector[@]}" --field path)"
  LABEL="$(python3 -m evaluation.model_runs "${selector[@]}" --field label)"
}
# After model selection, fixed-plan tests use that model's recorded plans.
if [[ -z "$query_override" && -n "$MODEL" && "$stage" != reference && "$stage" != model && "$stage" != score ]]; then
  selected_run="$(python3 -m evaluation.model_runs --work "$WORK" --model "$MODEL" --field path)"
  if [[ -f "$selected_run/run_config.json" ]]; then
    queries="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["queries_dir"])' "$selected_run/run_config.json")"
  elif [[ -d "$selected_run/queries" ]]; then
    queries="$selected_run/queries"
  fi
fi
[[ -z "$query_override" ]] || queries="$query_override"
annotations() {
  if [[ -f "$WORK/annotations/$LABEL/ratings.csv" ]]; then
    printf 'Existing annotations preserved: %s\n' "$WORK/annotations/$LABEL/ratings.csv"
  else
    evaluate annotations --manifest "$manifest" --gold "$gold" --reference-scope published_gold --reference-source "$REFERENCE_SOURCE" --run "$run" --output "$WORK/annotations/$LABEL"
  fi
  printf 'Next: classify value_correct in %s, then execute 04_score.sh --label %s\n' "$WORK/annotations/$LABEL/ratings.csv" "$LABEL"
}
case "$stage" in
  prepare)
    [[ -n "$PDF" && "$PDF" != /* ]] || { printf 'Provide a repository-relative --pdf.\n' >&2; exit 2; }
    if [[ ! -f "$manifest" ]]; then
      evaluate prepare --pdf "$PDF" --schema "$SCHEMA" --output "$WORK/dataset"
    else
      app python3 -c 'from pathlib import Path; import sys; from evaluation.common import load_manifest,digest,read_json,file_digest; m=load_manifest(Path(sys.argv[1])); assert len(m["documents"])==1 and m["documents"][0]["source_sha256"]==file_digest(Path(sys.argv[2])) and m["schema_sha256"]==digest(read_json(Path(sys.argv[3]))), "Existing dataset differs; choose a new work directory"' "$manifest" "$PDF" "$SCHEMA"
    fi
    evaluate import-gold --manifest "$manifest" --gold "$GOLD" --mapping "$MAPPING" --output "$gold";;
  reference)
    if [[ -z "$MODEL" ]]; then
      MODEL="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["schema"]["model"])' "$manifest")"
      model_args=(--model "$MODEL")
    fi
    resolve_model
    document_id="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["documents"][0]["document_id"])' "$manifest")"
    if [[ -f "$model_run/$document_id/final_response.json" && ${#resume[@]} == 0 ]]; then
      app python3 -c 'from pathlib import Path; import sys; from evaluation.common import load_manifest,digest,read_json; from evaluation.scoring import load_records; m=load_manifest(Path(sys.argv[1])); r=Path(sys.argv[2]); c=read_json(r/"bootstrap_contract.json"); assert c["model"]==sys.argv[3] and c["manifest_sha256"]==digest(m), "Existing run belongs to different inputs/model"; load_records(Path(sys.argv[1]),r); print("Existing model run preserved:",r)' "$manifest" "$model_run" "$MODEL"
    else
      app python3 -m evaluation.bootstrap --manifest "$manifest" --output "$model_run" --base-url "$BASE_URL" "${model_args[@]}" "${resume[@]}"
    fi
    printf 'Model %s saved as %s in %s. Next: 03_model.sh --model "%s"
' "$MODEL" "$LABEL" "$model_run" "$MODEL";;
  model)
    resolve_model
    run="$model_run"
    annotations;;
  single_a|dual|dual_no_recovery)
    condition="$stage"; LABEL="${LABEL:-$stage}"; run="$WORK/runs/$LABEL"
    evaluate run --manifest "$manifest" --queries "$queries" --configuration "$condition" --base-url "$BASE_URL" "${model_args[@]}" --output "$run" "${resume[@]}" "${dry[@]}"
    if ((${#dry[@]} == 0)); then annotations; fi;;
  score)
    if [[ -n "$LABEL" && -d "$WORK/runs/$LABEL" ]]; then
      run="$WORK/runs/$LABEL"
    else
      resolve_model; run="$model_run"
    fi
    evaluate score --manifest "$manifest" --gold "$gold" --run "$run" --ratings "$WORK/annotations/$LABEL/ratings.csv" --label "$LABEL" --output "$WORK/scores/$LABEL";;
  compare_models)
    [[ -n "$left" && -n "$right" && "$left" != "$right" ]] || { printf 'Provide distinct --left and --right labels.\n' >&2; exit 2; }
    evaluate compare --scores "$WORK/scores/$left" "$WORK/scores/$right" --output "$WORK/comparisons/${left}_vs_${right}";;
  ingestion)
    evaluate ingestion --manifest "$manifest" --output "$WORK/ingestion" "${dry[@]}"
    if ((${#dry[@]} == 0)); then evaluate score-ingestion-gold --manifest "$manifest" --gold "$gold" --results "$WORK/ingestion" --output "$WORK/scores_ingestion"; fi;;
  retrieval)
    evaluate retrieval --manifest "$manifest" --queries "$queries" --variant hybrid_no_lexical_reserve --variant hybrid_no_neighbours --output "$WORK/retrieval"
    evaluate score-retrieval-gold --manifest "$manifest" --gold "$gold" --results "$WORK/retrieval" --output "$WORK/scores_retrieval";;
  representation) evaluate representation --manifest "$manifest" --gold "$gold" --output "$WORK/representation";;
  queries)
    evaluate query-checks --manifest "$manifest" --gold "$gold" --queries "$queries" --output "$WORK/query_checks"
    printf 'Classify adequacy and component_coverage in %s/query_checks/ratings.csv; then run 09_score_queries.sh.\n' "$WORK";;
  score_queries) evaluate score-query-checks --checks "$WORK/query_checks" --ratings "$WORK/query_checks/ratings.csv" --output "$WORK/scores_queries";;
  compare_conditions)
    evaluate compare --scores "$WORK/scores/single_a" "$WORK/scores/dual" --output "$WORK/comparisons/agents"
    evaluate compare --scores "$WORK/scores/dual" "$WORK/scores/dual_no_recovery" --output "$WORK/comparisons/recovery";;
  audit)
    LABEL="${LABEL:-dual}"
    if [[ -n "$LABEL" && -d "$WORK/runs/$LABEL" ]]; then
      run="$WORK/runs/$LABEL"
    elif [[ -n "$MODEL" ]]; then
      resolve_model; run="$model_run"
    else
      LABEL="${LABEL:-dual}"; run="$WORK/runs/$LABEL"
    fi
    evaluate audit-cases --manifest "$manifest" --run "$run" --output "$WORK/audit/$LABEL";;
  aggregate)
    [[ -n "$LABEL" && ${#extra[@]} -ge 2 ]] || { printf 'Provide --label and -- SCORE_DIR_1 SCORE_DIR_2 ... for offline aggregation.\n' >&2; exit 2; }
    evaluate aggregate-scores --scores "${extra[@]}" --output "$WORK/aggregates/$LABEL";;
  *) printf 'Unknown stage: %s\n' "$stage" >&2; exit 2;;
esac
