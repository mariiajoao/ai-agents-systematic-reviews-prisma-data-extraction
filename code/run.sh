#!/bin/bash


set -e

export PDF="pdfs/pdfs_mendelian_randomization_studies/sample_18.pdf"
export WORK="evaluation_workspace/sample_18_run_repeated"
export SCHEMA="extract.json"

./evaluation/scripts/00_setup.sh
./evaluation/scripts/01_prepare.sh

./evaluation/scripts/02_reference.sh --model "qwen3:30b"
./evaluation/scripts/03_model.sh --model "qwen3:30b"

# ./evaluation/scripts/02_reference.sh --model "qwen2.5:14b"
# ./evaluation/scripts/03_model.sh --model "qwen2.5:14b"

# ./evaluation/scripts/02_reference.sh --model "mistral-small3.2:24b"
# ./evaluation/scripts/03_model.sh --model "mistral-small3.2:24b"

# ./evaluation/scripts/02_reference.sh --model "gpt-oss:20b"
# ./evaluation/scripts/03_model.sh --model "gpt-oss:20b"

set -e

export PDF="pdfs/pdfs_mendelian_randomization_studies/sample_22.pdf"
export WORK="evaluation_workspace/sample_22_run_repeated"
export SCHEMA="extract.json"

./evaluation/scripts/00_setup.sh
./evaluation/scripts/01_prepare.sh

./evaluation/scripts/02_reference.sh --model "qwen3:30b"
./evaluation/scripts/03_model.sh --model "qwen3:30b"

# ./evaluation/scripts/02_reference.sh --model "qwen2.5:14b"
# ./evaluation/scripts/03_model.sh --model "qwen2.5:14b"

# ./evaluation/scripts/02_reference.sh --model "mistral-small3.2:24b"
# ./evaluation/scripts/03_model.sh --model "mistral-small3.2:24b"

# ./evaluation/scripts/02_reference.sh --model "gpt-oss:20b"
# ./evaluation/scripts/03_model.sh --model "gpt-oss:20b"
