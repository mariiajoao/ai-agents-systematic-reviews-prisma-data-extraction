# Reprodução e verificação

## Conferência offline

Os verificadores usam Python e os ficheiros distribuídos, sem chamadas a modelos:

```sh
python3 scripts/verificar_pacote.py
python3 scripts/auditar_resultados.py --root . --output /tmp/prisma-auditoria
python3 analysis/check_offline.py --output /tmp/prisma-analises.json
python3 supplementary/baseline_mesma_ingestao/avaliacao_2026-10-27/verificar_comparacao.py
python3 supplementary/avaliacao_independente/analisar_avaliacao.py --output /tmp/prisma-segundo-avaliador
python3 supplementary/repeticoes_qwen3_2026-10-27/analisar_repeticoes.py
python3 supplementary/retoma_qwen3_2026-10-28/verificar_resultados.py
```

Os comandos de análise escrevem os resultados de conferência em `/tmp/`. As notas e saídas arquivadas não são substituídas. A baseline é recalculada a partir das 45 saídas e classificações adotadas; a concordância é recalculada do Excel recebido e das notas da autora; as repetições são confrontadas com as saídas, tempos e contratos publicados; a retoma preserva os 15 checkpoints e as condições dos 11 artigos afetados.

O verificador geral confere hashes, exportações, formatos brutos, referências canónicas, classificações, rankings, bibliografia e identidade do código. As respostas brutas com fences e os checkpoints originalmente malformados permanecem identificados em `provenance/raw_response_formats.json`; não são corrigidos silenciosamente.

## Gráficos

```sh
python3 analysis/reproduce_figures.py --output-dir /tmp/prisma-figuras
```

A geração dos seis gráficos requer Matplotlib e NumPy compatíveis. O verificador das contagens utiliza apenas a biblioteca padrão. Os scripts leem classificações e medições já guardadas; não fazem novas extrações. O conteúdo numérico é verificável, mas os bytes das imagens podem variar com as fontes e versões das ferramentas.

## Organização dos dados

- `assessments/primary/avaliacao_qwen3_final.csv` é a tabela principal de 171 alvos.
- `assessments/primary/comparacao_modelos_ampliada.csv` contém 153 registos de comparação, com o estado de origem preservado separadamente da adoção das classificações na dissertação.
- `assessments/supplementary/AVALIACAO_RECUPERACAO_6_ARTIGOS.csv` é a avaliação canónica de 324 casos de recuperação, com 102 casos aplicáveis por modo.
- `analysis/assessments/` conserva as colunas selecionadas das avaliações de ingestão, consultas, A/B e adjudicação.
- `analysis/retrieval_rankings/` liga os 324 casos aos IDs, ranks, localizações e scores. O texto dos chunks e imagens foi omitido, com os respetivos hashes.
- Os registos intermédios de A/B, recuperação e adjudicação permanecem nas corridas selecionadas, incluindo falhas.

Os nomes e caminhos foram normalizados para publicação. Os manifestos mantêm hashes de origem e da exportação e descrevem as transformações. Os valores científicos e as notas usadas nos resultados não foram alterados para preparar a release.

## Código das experiências

A distribuição executável está em `code/`; executar os comandos da aplicação a partir desse diretório. O snapshot em `provenance/recorded_code/` contém os 41 ficheiros nomeados pelos contratos guardados. O verificador confere as 1 066 identidades registadas contra esse snapshot.

```sh
sha256sum -c provenance/recorded_code.sha256
```

O snapshot é um registo de identidade e não uma instalação autónoma de toda a aplicação. O código, scripts de análise e instruções publicados podem conter correções de caminhos ou documentação, identificadas nos manifestos. Os hashes históricos dos inputs, modelos e código não são substituídos por hashes de versões posteriores.

## Nova execução

Obter os PDFs identificados em `external_inputs/documents.csv` e conferir os hashes. Obter os modelos sob as respetivas licenças e conferir os digests registados nas corridas. As configurações Docker fornecidas usam Python 3.12.3, Ollama e o runtime NVIDIA; os requisitos e comandos da interface/CLI estão em `code/README.md`.

Exemplo após obter os inputs:

```sh
cd code
docker compose up -d --build
docker compose exec -T ollama ollama pull qwen3:30b
docker compose exec -T ollama ollama pull qwen3-vl:30b
./run_samples.sh --pdf-dir pdfs/local --schema extract.json --model qwen3:30b
```

A construção das imagens obtém dependências e modelos de embeddings/Nemotron. O pacote mantém as versões diretas registadas; não constitui um lock completo das dependências transitivas ou uma reprodução binária de todas as chamadas. Tags mutáveis e novos downloads não garantem os mesmos modelos. Uma repetição comparável exige os mesmos inputs, esquema, digests, condições e fingerprints de ingestão/indexação.

Não foram instalados modelos nem executada inferência durante a preparação desta release. As classificações arquivadas não devem ser aplicadas a saídas novas sem a respetiva avaliação.

## Arquivo da versão

Depois de preencher o DOI real e a data de publicação:

```sh
python3 scripts/verificar_pacote.py --update-checksums
python3 scripts/verificar_pacote.py --ready --archive ../artefactos_tese_v1.0.0.zip
```

O ZIP fica fora da pasta do repositório e recebe um ficheiro SHA-256. Deve ser o mesmo arquivo na release GitHub e no Zenodo. Reservar um DOI não equivale a publicar o depósito. Uma mudança posterior dos ficheiros exige conferir os metadados, atualizar os checksums e gerar novamente o arquivo.
