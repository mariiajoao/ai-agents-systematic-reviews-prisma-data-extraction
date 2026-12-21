#!/usr/bin/env python3
"""Repeat only the recorded failed Qwen3 fields, in separate output directories.

Verification needs only the Python standard library. Execution uses the original
project's dependencies, ingestion, schema and field pipeline. No inputs or code
files in the original project are modified by this script.
"""
from __future__ import annotations

import argparse
import ast
import csv
import difflib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

HERE = Path(__file__).resolve().parent
MODEL = "qwen3:30b"
SAFE_PREFIXES = ("EXTRACTION_", "FINAL_", "ADJUDICATOR_", "VLM_", "OLLAMA_", "EMBEDDING_", "RAG_")
OLD_COMPLETENESS = """    selected_completeness = (
        _safe_float(selected.completeness_confidence, minimum=0.0, maximum=1.0) if selected.completeness_confidence is not None else None
        if selected is not None and selected.final_value is not None
        else 0.0
    )"""
NEW_COMPLETENESS = """    selected_completeness = (
        (_safe_float(selected.completeness_confidence, minimum=0.0, maximum=1.0) if selected.completeness_confidence is not None else None)
        if selected is not None and selected.final_value is not None
        else 0.0
    )"""


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def repair_missing_result(source):
    """Correct only the precedence of the guard for a missing selected result."""
    if source.count(OLD_COMPLETENESS) == 1:
        return source.replace(OLD_COMPLETENESS, NEW_COMPLETENESS, 1), True
    tree = ast.parse(source)
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef)
               and n.name == "_expand_adjudication_decision"), None)
    if fn:
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and
                    t.id == "selected_completeness" for t in node.targets):
                if isinstance(node.value, ast.IfExp) and "selected is not None" in ast.unparse(node.value.test):
                    return source, False
    raise ValueError("A resolução tem uma versão diferente. A correção não foi aplicada automaticamente.")


def project_path(root, value):
    path = Path(value)
    if path.is_absolute():
        # Historical records were normally written inside the /app mount.
        if path == Path("/app") or Path("/app") in path.parents:
            path = path.relative_to("/app")
        else:
            return path.resolve()
    return (root / path).resolve()


def checkpoint_paths(source):
    found = {}
    for path in sorted((source / "fields").glob("*/field_final.json")):
        field = read(path)
        name = field["field_name"]
        if name in found:
            raise ValueError(f"Checkpoint duplicado: {source}: {name}")
        found[name] = path
    return found


def verify(root):
    """Resolve the frozen 15-case list; never infer failure from QA or grades."""
    cases = read(HERE / "falhas_historicas.json")
    jobs = []
    for case in cases["documents"]:
        source = root / case["output_dir"]
        final = read(source / "final_response.json")
        meta = final.get("metadata", {})
        if meta.get("model") != MODEL:
            raise ValueError(f"O modelo não é {MODEL}: {source}")
        fields = {f["field_name"]: f for f in final["final_fields"]}
        failed = {name for name, field in fields.items() if field.get("status") == "failed"}
        explicit = {f["field_name"] for f in final.get("failed_fields", [])}
        expected = set(case["failed_fields"])
        if failed != expected or explicit != expected:
            raise ValueError(f"As falhas mudaram em {case['article']}: esperado {sorted(expected)}, encontrado {sorted(failed)}")
        paths = checkpoint_paths(source)
        schema_path = project_path(root, meta["schema_path"])
        schema = read(schema_path)
        names = [f["field_name"] for f in schema["fields"]]
        if len(names) != len(set(names)) or set(paths) != set(names) or set(fields) != set(names):
            raise ValueError(f"Schema/checkpoints incompletos em {source}")
        for name, path in paths.items():
            field = read(path)
            if field != fields[name]:
                raise ValueError(f"Campo local e resposta agregada divergem: {path}")
            if not (path.parent / "task_4_quality.json").is_file():
                raise ValueError(f"Falta o checkpoint de qualidade: {path.parent}")
        contract = read(source / "execution_contract.json")["contract"]
        paper = project_path(root, meta["paper_dir"])
        for relative, expected_hash in contract["source"].items():
            path = paper / relative
            if not path.is_file() or digest(path) != expected_hash:
                raise ValueError(f"A ingestão mudou: {path}")
        for relative, expected_hash in contract["code"].items():
            path = root / relative
            if not path.is_file() or digest(path) != expected_hash:
                raise ValueError(f"O código difere do histórico: {relative}. Conserva a versão usada na tese.")
        if meta.get("source_sha256") != contract.get("pdf_sha256"):
            raise ValueError(f"Identidade do PDF divergente: {source}")
        pdf = project_path(root, meta["source_path"])
        if not pdf.is_file() or digest(pdf) != contract["pdf_sha256"]:
            raise ValueError(f"O PDF original mudou ou está em falta: {pdf}")
        jobs.append({**case, "schema": str(schema_path.relative_to(root)),
                     "paper_dir": str(paper.relative_to(root)),
                     "source_final_sha256": digest(source / "final_response.json"),
                     "schema_sha256": digest(schema_path),
                     "preserved_fields": {name: {"path": str(path.relative_to(source)), "sha256": digest(path)}
                                          for name, path in paths.items() if name not in failed},
                     "historical_contract": contract})
    count = sum(len(j["failed_fields"]) for j in jobs)
    if count != 15:
        raise ValueError(f"Esperavam-se 15 campos; foram encontrados {count}.")
    repair_missing_result((root / "agents/crew_pipeline.py").read_text())
    return jobs


def prepare(root, output, timeout, embedding_path):
    jobs = verify(root)
    if output == root or any(output == root / j["output_dir"] or
            (root / j["output_dir"]) in output.parents for j in jobs):
        raise ValueError("A pasta de retoma tem de ser diferente dos resultados originais.")
    config = {"version": 1, "model": MODEL, "timeout": timeout,
              "embedding_path_override": embedding_path,
              "runner_sha256": digest(Path(__file__)), "jobs": jobs}
    manifest = output / "retoma_manifest.json"
    if manifest.exists():
        if read(manifest) != config:
            raise ValueError("A configuração/inputs da retoma mudaram. Usa uma pasta de resultados nova.")
        return config
    if output.exists() and any(output.iterdir()):
        raise ValueError("A pasta de resultados já contém ficheiros sem manifesto. Escolhe outra.")
    output.mkdir(parents=True, exist_ok=True)
    write(manifest, config)
    return config


def assert_preserved(root, output, job):
    source = root / job["output_dir"]
    if digest(source / "final_response.json") != job["source_final_sha256"]:
        raise ValueError("O resultado original foi alterado durante a retoma.")
    for item in job["preserved_fields"].values():
        if digest(source / item["path"]) != item["sha256"] or digest(output / item["path"]) != item["sha256"]:
            raise ValueError(f"Um campo que devia ser preservado foi alterado: {item['path']}")
    validate_retry_markers(output, set(job["failed_fields"]))


def validate_retry_markers(output, selected):
    """Abort outside the pipeline's field-error catcher if saved results changed."""
    for path in (output / "retoma_checkpoints").glob("*.json"):
        if path.stem not in selected:
            raise ValueError(f"Marcador fora dos campos autorizados: {path.name}")
        record = read(path)
        if record.get("outcome") == "exception":
            if not isinstance(record.get("error"), str):
                raise ValueError(f"Marcador de erro inválido: {path}")
            continue
        if record.get("outcome") != "returned":
            raise ValueError(f"Marcador de resultado inválido: {path}")
        checkpoint = (output / record["checkpoint"]).resolve()
        if output.resolve() not in checkpoint.parents or digest(checkpoint) != record["sha256"]:
            raise ValueError(f"O checkpoint retomado mudou: {path.stem}")
        if read(checkpoint).get("field_name") != path.stem:
            raise ValueError(f"O marcador corresponde a outro campo: {path}")


def cached_field(pipeline, kwargs, status):
    folder = kwargs["output_dir"] / "fields" / f"{kwargs['field_index']:03d}_{pipeline._slugify_field_name(kwargs['field'].field_name)}"
    field = pipeline.AdjudicationFieldOutput.model_validate(read(folder / "field_final.json"))
    quality = pipeline.QAOutput.model_validate(read(folder / "task_4_quality.json"))
    evidence = {label: read(folder / f"task_2{label.lower()}_evidence_packet.json")
                if (folder / f"task_2{label.lower()}_evidence_packet.json").is_file() else {}
                for label in ("A", "B")}
    return field, evidence, quality, {"total": {"seconds": 0.0, "status": status}}


def install_failed_only(pipeline, selected, markers):
    original = pipeline._run_single_field

    def selected_only(**kwargs):
        name = kwargs["field"].field_name
        if name not in selected:
            print(f"RETOMA: preservar {name} (sem chamadas ao modelo)", flush=True)
            return cached_field(pipeline, kwargs, "preserved_historical_checkpoint")
        marker = markers / f"{name}.json"
        if marker.is_file():
            record = read(marker)
            if record.get("outcome") == "exception":
                # Let the normal document loop materialise the same failure,
                # but never spend another model call on a finished attempt.
                print(f"RETOMA: {name} já falhou nesta tentativa; não repetir", flush=True)
                raise RuntimeError(record["error"])
            if digest(kwargs["output_dir"] / record["checkpoint"]) != record["sha256"]:
                raise ValueError(f"O checkpoint retomado mudou: {name}")
            print(f"RETOMA: {name} já foi repetido nesta tentativa; preservar", flush=True)
            return cached_field(pipeline, kwargs, "preserved_retry_checkpoint")
        print(f"RETOMA: executar APENAS o campo falhado {name}", flush=True)
        try:
            result = original(**kwargs)
            if result[0].status == "failed":
                raise RuntimeError(result[0].rationale or "O campo voltou a terminar com status failed.")
        except Exception as exc:
            write(marker, {"outcome": "exception", "error": str(exc), "error_type": type(exc).__name__})
            raise
        path = kwargs["output_dir"] / "fields" / f"{kwargs['field_index']:03d}_{pipeline._slugify_field_name(name)}" / "field_final.json"
        write(marker, {"outcome": "returned", "checkpoint": str(path.relative_to(kwargs["output_dir"])), "sha256": digest(path)})
        return result

    pipeline._run_single_field = selected_only


def verify_models(base_url, expected):
    with urllib.request.urlopen(base_url.rstrip("/") + "/api/tags", timeout=15) as response:
        installed = json.load(response).get("models", [])
    for name, identity in expected.items():
        current = next((m.get("digest") for m in installed if m.get("name") == name or m.get("model") == name), None)
        if not identity.get("verified") or not current or current != identity.get("digest"):
            raise ValueError(f"O modelo {name} está em falta ou tem um digest diferente do histórico.")


def worker(root, output, job, config, base_url):
    historical = job["historical_contract"]
    # Reproduce recorded scientific settings, not unrelated inherited switches.
    for key in list(os.environ):
        if key.startswith(SAFE_PREFIXES):
            os.environ.pop(key)
    os.environ.update({str(k): str(v) for k, v in historical["environment"].items()})
    os.environ.update(OLLAMA_MODEL=MODEL, OLLAMA_BASE_URL=base_url,
                      OLLAMA_TIMEOUT=str(config["timeout"]), SKIP_CONTEXT_SELFTEST="1",
                      EXTRACTION_RETRY_MODE="failed_only")
    if config["embedding_path_override"]:
        os.environ["EMBEDDING_MODEL_PATH"] = config["embedding_path_override"]
    embedding_path = os.environ.get("EMBEDDING_MODEL_PATH")
    if embedding_path and not Path(embedding_path).is_dir():
        raise ValueError(f"Encoder local indisponível: {embedding_path}. Usa o Docker do projeto ou --embedding-model-path.")
    verify_models(base_url, historical["models"])
    source_path = root / "agents/crew_pipeline.py"
    source = source_path.read_text()
    fixed, changed = repair_missing_result(source)
    node = next(n for n in ast.parse(fixed).body if isinstance(n, ast.FunctionDef)
                and n.name == "_expand_adjudication_decision")
    function = ast.get_source_segment(fixed, node)
    patch_hash = hashlib.sha256(function.encode()).hexdigest()
    os.environ["EXTRACTION_RETRY_RESOLUTION_SHA256"] = patch_hash
    os.chdir(root)
    sys.path.insert(0, str(root))
    from agents import crew_pipeline as pipeline
    if changed:
        import __future__
        code = compile(function, str(source_path) + "[retoma-none-guard]", "exec",
                       flags=__future__.annotations.compiler_flag)
        exec(code, pipeline.__dict__)
    output.mkdir(parents=True, exist_ok=True)
    (output / "correcao_none.diff").write_text("".join(difflib.unified_diff(
        source.splitlines(True), fixed.splitlines(True), fromfile="original", tofile="retoma")))
    write(output / "condicoes_retoma.json", {"selected_failed_fields": job["failed_fields"],
          "timeout_seconds": config["timeout"], "context_tokens": int(os.environ.get("OLLAMA_NUM_CTX", "16384")),
          "missing_result_guard_fixed_in_memory": changed, "resolution_function_sha256": patch_hash,
          "original_code_sha256": digest(source_path), "context_diagnostic_probe_skipped": True})
    # Validate every cached field before the pipeline catches per-field errors.
    checkpoints = checkpoint_paths(output)
    for name in checkpoints:
        pipeline.AdjudicationFieldOutput.model_validate(read(checkpoints[name]))
        pipeline.QAOutput.model_validate(read(checkpoints[name].parent / "task_4_quality.json"))
    assert_preserved(root, output, job)
    install_failed_only(pipeline, set(job["failed_fields"]), output / "retoma_checkpoints")
    pipeline.run_pipeline(root / job["paper_dir"], root / job["schema"], output,
                          model_name=MODEL, base_url=base_url)
    assert_preserved(root, output, job)
    verify_models(base_url, historical["models"])
    write(output / "retoma_concluida.json", {"final_response_sha256": digest(output / "final_response.json"),
          "selected_fields": job["failed_fields"], "preserved_fields_unchanged": True})


def export_summary(root, output, config):
    rows = []
    for job in config["jobs"]:
        before = read(root / job["output_dir"] / "final_response.json")
        after_path = output / job["article"] / "final_response.json"
        done = (after_path.parent / "retoma_concluida.json").is_file()
        old = {f["field_name"]: f for f in before["final_fields"]}
        new = {f["field_name"]: f for f in read(after_path)["final_fields"]} if done else {}
        errors = {f["field_name"]: f.get("error", "") for f in before["failed_fields"]}
        for name in job["failed_fields"]:
            field = new.get(name, {})
            rows.append({"Artigo": job["article"], "Field": name, "Estado original": old[name]["status"],
                         "Erro original": errors.get(name, ""), "Estado retomado": field.get("status", "pendente"),
                         "Valor retomado": json.dumps(field.get("final_value"), ensure_ascii=False) if done else "",
                         "Nota (preencher)": "", "Justificação (opcional)": ""})
    # This is an execution export, not an assessment sheet to overwrite on resume.
    path = output / "comparacao_original_retomado.csv"
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            previous = {(row["Artigo"], row["Field"]): row for row in csv.DictReader(stream, delimiter=";")}
        for row in rows:
            old = previous.get((row["Artigo"], row["Field"]), {})
            manual = {key: old.get(key, "") for key in ("Nota (preencher)", "Justificação (opcional)")}
            if any(manual.values()):
                if any(old.get(key) != row[key] for key in ("Estado retomado", "Valor retomado")):
                    raise ValueError("O CSV contém notas para uma resposta diferente. Arquiva uma cópia antes de voltar a exportar; as notas não foram sobrescritas.")
                row.update(manual)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), delimiter=";")
        writer.writeheader(); writer.writerows(rows)
    counts = {"failed_fields_original": len(rows),
              "pending": sum(r["Estado retomado"] == "pendente" for r in rows),
              "still_failed": sum(r["Estado retomado"] == "failed" for r in rows),
              "resolved_execution": sum(r["Estado retomado"] not in {"pendente", "failed"} for r in rows),
              "returned_values": sum(r["Estado retomado"] not in {"pendente", "failed"}
                                     and r["Valor retomado"] not in {"", "null"} for r in rows),
              "not_reported": sum(r["Estado retomado"] == "not_reported" for r in rows),
              "no_value_without_execution_failure": sum(r["Estado retomado"] not in {"pendente", "failed"}
                                     and r["Valor retomado"] == "null" for r in rows)}
    write(output / "resumo_retoma.json", counts)
    print(json.dumps(counts, ensure_ascii=False, indent=2))


def execute(root, output, config, base_url):
    for index, job in enumerate(config["jobs"], 1):
        folder = output / job["article"]
        marker = folder / "retoma_concluida.json"
        if marker.is_file():
            if read(marker)["final_response_sha256"] != digest(folder / "final_response.json"):
                raise ValueError(f"Resultados de retoma alterados: {folder}")
            assert_preserved(root, folder, job)
            print(f"{job['article']}: tentativa já concluída; preservar mesmo se ainda houver falhas.", flush=True)
            continue
        if not folder.exists():
            temp = output / (job["article"] + ".preparar")
            if temp.exists(): shutil.rmtree(temp)
            shutil.copytree(root / job["output_dir"], temp,
                            ignore=shutil.ignore_patterns("*.log", "*.lock", ".locks"))
            temp.rename(folder)
        print(f"[{index}/{len(config['jobs'])}] {job['article']}: {', '.join(job['failed_fields'])}", flush=True)
        command = [sys.executable, str(Path(__file__).resolve()), "_worker", "--project-root", str(root),
                   "--output", str(output), "--article", job["article"], "--base-url", base_url]
        with (folder / "retoma_extraction.log").open("a", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, errors="replace", start_new_session=True)
            try:
                for line in process.stdout:
                    log.write(line); log.flush()
                    if line.startswith("RETOMA:"): print(line, end="", flush=True)
                code = process.wait()
            except BaseException:
                import signal
                os.killpg(process.pid, signal.SIGTERM)
                process.wait()
                raise
        export_summary(root, output, config)
        if code:
            raise RuntimeError(f"A retoma parou em {job['article']}. Consulta {folder / 'retoma_extraction.log'}. Não foram repetidos outros artigos.")
    export_summary(root, output, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verificar", "preparar", "executar", "exportar", "_worker"])
    parser.add_argument("--project-root", type=Path, default=HERE.parent)
    parser.add_argument("--output", type=Path, default=Path("resultados_retoma_qwen3"))
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--embedding-model-path")
    parser.add_argument("--base-url", default=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"))
    parser.add_argument("--article", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.project_root.resolve()
    output = project_path(root, args.output)
    if args.timeout < 1800: parser.error("Usa um timeout de pelo menos 1800 segundos.")
    if args.action == "verificar":
        jobs = verify(root)
        for job in jobs: print(job["article"] + ": " + ", ".join(job["failed_fields"]))
        print("\nVerificados 15 campos falhados em 11 artigos; nenhum modelo foi carregado ou chamado.")
        return
    if args.action == "_worker":
        config = read(output / "retoma_manifest.json")
        job = next(j for j in config["jobs"] if j["article"] == args.article)
        worker(root, output / job["article"], job, config, args.base_url)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / ("." + output.name + ".lock")).open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "exportar":
            export_summary(root, output, read(output / "retoma_manifest.json"))
            return
        config = prepare(root, output, args.timeout, args.embedding_model_path)
        if args.action == "executar": execute(root, output, config, args.base_url)
        else: print(output / "retoma_manifest.json")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, StopIteration) as exc:
        print(f"ERRO: {exc}", file=sys.stderr)
        sys.exit(1)
