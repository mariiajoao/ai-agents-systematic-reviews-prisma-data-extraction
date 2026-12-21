# Proveniência

- `source_manifest.json`: caminhos publicados, origens, hashes e transformações das exportações.
- `checksums.sha256`: identidade dos ficheiros da release.
- `recorded_code/`, `recorded_code_manifest.json` e `recorded_code.sha256`: os 41 ficheiros de código identificados pelos contratos das corridas.
- `code_hash_comparison.json`: 1 066 identidades registadas, conferidas contra o snapshot.
- `raw_response_formats.json`: respostas com fences e checkpoints malformados conservados como registos da execução.
- `excluded_files.json`: identidades dos inputs/artefactos omitidos das árvores selecionadas; não é um inventário de todo o computador.
- `duplicate_runs.json`: quatro cópias de árvores omitidas após comparação de todos os ficheiros; os caminhos canónicos são conservados.
- `initial_model_assessment.csv`: notas e comentários da comparação inicial de 72 respostas usados na consolidação; não são alvos adicionais.

A avaliação inicial teve como fonte o ficheiro `Book1.xlsx`, identificado no protocolo. Os rótulos públicos usam «avaliação inicial». As classificações reportadas são as adotadas na dissertação; os estados dos ficheiros de trabalho permanecem identificados onde necessário para rastrear a consolidação. Não foi realizada uma nova avaliação científica na preparação da release.

A cópia publicada da folha de 171 alvos usada na retoma tem um hash distinto do ficheiro de origem por normalização dos caminhos e rótulos. O resumo mantém `historical_assessment_sha256` e identifica separadamente `published_assessment_sha256`. Os valores e checkpoints da retoma são preservados.
