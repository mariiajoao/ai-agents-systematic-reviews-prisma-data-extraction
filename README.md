# AI Agents for Systematic Literature Reviews

Artefactos da dissertação de mestrado **AI Agents for Systematic Literature Reviews: Automating PRISMA-Based Structured Data Extraction**, de **Maria João Machado Sardinha**, Universidade de Aveiro.

Sistema de agentes de inteligência artificial para extração estruturada de dados de artigos científicos, com recuperação híbrida, evidência associada às respostas e um registo de decisão inspecionável. A avaliação incide sobre 19 artigos de aleatorização mendeliana e um esquema de nove campos.

**Versão:** 1.0.0 · **Data:** 21 de dezembro de 2026  
**DOI:** [10.5281/zenodo.25467240](https://doi.org/10.5281/zenodo.25467240)

## Conteúdo

| Pasta | Conteúdo |
|---|---|
| `code/` | Código do sistema, interface, configurações, dependências e testes. |
| `schemas/` | Esquema de extração usado na avaliação. |
| `runs/` | Corridas guardadas, propostas alternativas, decisões, resultados e falhas. |
| `assessments/` | Classificações, justificações, protocolo e notas do segundo avaliador. |
| `analysis/` | Dados de análise, rankings de recuperação e geradores dos gráficos. |
| `supplementary/` | Baseline integral, recuperação, repetições, segunda classificação e retoma dos campos falhados. |
| `external_inputs/` | Identificadores e bibliografia dos artigos de entrada. |
| `provenance/` | Origem dos ficheiros, transformações e hashes. |
| `scripts/` | Verificação dos artefactos e auditoria dos resultados. |
| `metadata/` | Metadados da versão. |

Os PDFs dos artigos e os pesos dos modelos não integram a distribuição.

## Licenças

Código e scripts: [MIT](LICENSE-CODE). Dados e documentação próprios: [CC BY 4.0](LICENSE-DATA). O material de terceiros mantém os respetivos direitos, identificados em [THIRD_PARTY.md](THIRD_PARTY.md).
