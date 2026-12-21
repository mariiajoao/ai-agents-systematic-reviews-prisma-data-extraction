# AI Agents for Systematic Literature Reviews

Artefactos da dissertação de mestrado **AI Agents for Systematic Literature Reviews: Automating PRISMA-Based Structured Data Extraction**, de **Maria João Machado Sardinha**, Universidade de Aveiro.

Este repositório reúne o código, o esquema de extração, as corridas e as classificações que sustentam os resultados apresentados na dissertação. As classificações primárias adotadas são atribuídas à autora, segundo o método descrito na tese. As 27 classificações do segundo avaliador são identificadas separadamente.

## Verificar os resultados guardados

A partir da raiz do repositório:

```sh
python3 scripts/verificar_pacote.py
python3 scripts/auditar_resultados.py --root . --output /tmp/prisma-auditoria
python3 analysis/check_offline.py --output /tmp/prisma-analises.json
```

Estes comandos usam os registos guardados e não executam os modelos. As instruções de reprodução estão em [REPRODUCIBILITY.md](REPRODUCIBILITY.md). Para executar o sistema, consultar [code/README.md](code/README.md).

## Conteúdo

| Pasta | Conteúdo |
|---|---|
| `code/` | Ingestão, recuperação, agentes, backend, interface, dependências, Docker e testes. |
| `schemas/` | Esquema MR de nove campos usado na avaliação. |
| `runs/evaluation_workspace/` | Corridas canónicas Qwen3, modelos comparados e duas repetições. |
| `runs/additional_models/` | Registos adicionais Mistral/GPT-OSS dos artigos 18, 19 e 22. As cópias idênticas dos artigos 16/17 foram omitidas; os originais canónicos permanecem. |
| `runs/fulltext_baseline/` | 45 chamadas da baseline com o artigo preparado integral em contexto, respostas e estados. |
| `assessments/` | Classificações, justificações, referências, protocolo e auditoria. |
| `analysis/` | Folhas selecionadas, dados/geradores de gráficos e rankings estruturais de recuperação. |
| `supplementary/` | Baseline, segunda classificação, recuperação, repetições e retoma dos campos falhados. |
| `external_inputs/` | Identificadores, bibliografia e hashes dos 19 artigos. |
| `provenance/` | Identidades de origem, transformações, exclusões e snapshot do código registado. |
| `metadata/` | Metadados da release e identificadores de publicação. |

## Resultados e método

A avaliação principal Qwen3 abrange 171 alvos: 156 respostas, com 144 classificações completas, 10 parciais e duas incorretas; 15 alvos falharam. O crédito total representa 84,2% dos alvos e 92,3% das respostas devolvidas. Os valores de `Nota para contas` preservam as normalizações usadas na dissertação.

Na comparação emparelhada de 45 alvos, o workflow e a baseline integral obtiveram ambos 38 respostas com crédito total (84,4%). O workflow devolveu 40 respostas e a baseline 43. O contributo adicional é a recuperação, a retenção de alternativas e um registo de decisão inspecionável. Não foi demonstrada uma vantagem de exatidão. O contexto de 16 384 tokens do workflow foi uma escolha de configuração; a baseline utilizou 65 536 tokens.

As 149 respostas textuais e as sete respostas visuais são identificadas separadamente. A verificação textual é condicionada pelo mecanismo que rejeita respostas sem excerto localizado na fonte. As descrições visuais produzidas pelo modelo não são citações literais.

A classificação primária seguiu a comparação com a referência publicada e a consulta dos artigos originais para respostas não equivalentes, sem ocultação da identidade do modelo. A segunda classificação foi realizada por outro avaliador, sem especialização no domínio e sem conhecer o modelo ou as notas da autora. A amostra de 27 respostas foi intencional e não incluiu notas 0 nem falhas: houve concordância em 24/27 classificações (88,9%; kappa de Cohen de 0,34).

Os registos de comparação cobrem 279 alvos artigo–campo–modelo únicos. As duas repetições acrescentam 18 registos dos mesmos alvos, sem ampliar a amostra independente. A retoma dos 15 campos falhados é apresentada separadamente, preservando a avaliação principal.

## Código e proveniência

`code/` contém a distribuição executável.

## Inputs externos e licenças

Os PDFs dos artigos, imagens, textos integrais derivados, pesos dos modelos, dependências instaladas e dados privados da aplicação não são distribuídos. Os 19 artigos estão identificados em `external_inputs/documents.csv`; uma nova execução exige obter os inputs e modelos e preparar o ambiente descrito.

Código e scripts: MIT. Dados e documentação próprios: CC BY 4.0. Os excertos e valores publicados de terceiros mantêm os respetivos direitos. Consultar `LICENSE`, `LICENSE-CODE`, `LICENSE-DATA` e `THIRD_PARTY.md`.

O URL e o DOI da versão são registados em `metadata/release.json` e `CITATION.cff`. O DOI deve ser preenchido com o identificador real antes da publicação arquivada.
