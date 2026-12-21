# Avaliação (1 PDF de cada vez)

Os scripts estão em `evaluation/scripts/`.
Não são precisos outputs anteriores.
Executar a partir de `code/`, pela ordem abaixo. Todos os caminhos dos comandos seguintes são relativos a esse diretório.
`02_reference.sh` executa o pipeline completo para cada modelo: cada um gera as suas queries e respostas.
Estas são as execuções usadas na comparação de modelos.
Nas ablações posteriores, usam-se os planos congelados do modelo escolhido.

## Configuração e preparação

```bash
export PDF="pdfs/pdfs_mendelian_randomization_studies/sample_16.pdf"
export WORK="evaluation_workspace/sample_16"
export SCHEMA="extract.json"

./evaluation/scripts/00_setup.sh
./evaluation/scripts/01_prepare.sh
./evaluation/scripts/02_reference.sh --model "qwen3:30b"
```

- `00`: verifica os testes automáticos do avaliador, inicia/reconstrói Docker e lista os modelos instalados.
- `01`: regista **só este PDF**, conserva o schema e importa os seus gold values.
- `02`: executa ingestão, indexação, planeamento A/B e extração dual com o modelo indicado; guarda os seus outputs e planos numa pasta própria. Não usa o gold nos prompts. Repetir para cada modelo textual instalado que se pretenda comparar.

Mudar `PDF` e `WORK` para outro artigo.
Usar uma pasta `WORK` nova para começar outra avaliação.
Todos os scripts aceitam `--help`; pode-se passar `--pdf`, `--work`, `--schema`, `--gold`, `--mapping`, `--reference-source`, `--compose` e `--base-url` em vez de variáveis.
Os caminhos devem ser relativos ao repositório e acessíveis dentro de `/app`.
Os defaults estão em `evaluation/scripts/config.sh`; outro schema/CSV exige rever o mapping.

## 1. Executar e comparar os modelos

O `02` que já executou com `qwen3:30b` **é a execução desse modelo**.
Não é preciso repetir a extração nem voltar ao `00`/`01`.
Os resultados antigos em `WORK/reference/` são reconhecidos e preservados.
Para modelos novos, os outputs ficam em `WORK/models/ETIQUETA/`; sem `--label`, a etiqueta é derivada do nome (por exemplo, `qwen2.5:14b` → `qwen2_5_14b`).
Usar uma etiqueta nova para repetir deliberadamente uma experiência.

Exemplo completo, incluindo o modelo já executado:

```bash
# Qwen3: usar os resultados que já tem, sem repetir inferências.
./evaluation/scripts/03_model.sh --model "qwen3:30b"
# Preencher WORK/annotations/qwen3_30b/ratings.csv.
./evaluation/scripts/04_score.sh --model "qwen3:30b"

# Outro modelo: executar o pipeline com as suas próprias queries.
./evaluation/scripts/02_reference.sh --model "qwen2.5:14b"
./evaluation/scripts/03_model.sh --model "qwen2.5:14b"
# Preencher WORK/annotations/qwen2_5_14b/ratings.csv.
./evaluation/scripts/04_score.sh --model "qwen2.5:14b"

./evaluation/scripts/05_compare_models.sh --left qwen3_30b --right qwen2_5_14b
```

Usar os nomes exatos da lista do Ollama.
Repetir **02 → 03 → classificação → 04** para cada modelo, depois `05` para os pares pretendidos.
Pode-se passar `--label` ao `02`, `03` e `04` para escolher outro nome de pasta.
O `03` só exporta os resultados para classificação; não executa outra extração.

**Classificação:** preencher apenas `value_correct` para A, B e final: `1` equivalente ao gold, `0.5` parcialmente equivalente, `0` incompatível/sem resposta quando o gold tem valor, vazio se não conseguirmos decidir.
Acrescentar justificação em `notes`; preservar os valores, hashes e restantes colunas.
Deixar `evidence_correct` e `location_correct` vazios.
Informação adicional não verificável pelo gold não é automaticamente um erro.

Comparar concordância, cobertura/falhas e tempos.
A comparação agora inclui o planeamento, extração e resolução do modelo textual; as queries **podem diferir**.
O modelo visual mantém-se constante.
`comparison_type: model_pipeline` identifica este protocolo.
Os restantes controlos devem coincidir; ver `shared_controls_verified`.

Escolher o modelo numa pequena seleção definida previamente; reservar outros PDFs para avaliação confirmatória ou declarar exploratória a avaliação que reutiliza a seleção.
A escolha com apenas um PDF é preliminar.

## 2. Ingestão, retrieval, queries e representação

Selecione o modelo que escolhemos antes destes testes.
Os scripts usam os planos guardados (ou `WORK/queries/` para a execução antiga em `reference/`).
Se foi escolhida uma etiqueta personalizada para o modelo, passar `--queries "WORK/models/ETIQUETA/queries"` aos testes posteriores, substituindo WORK/ETIQUETA pelos caminhos reais:

```bash
export MODEL="qwen3:30b"
./evaluation/scripts/06_ingestion.sh
./evaluation/scripts/07_retrieval.sh
./evaluation/scripts/08_queries.sh
# Preencher WORK/query_checks/ratings.csv antes da linha seguinte.
./evaluation/scripts/09_score_queries.sh
./evaluation/scripts/10_representation.sh
```

| Script | O que avalia |
|---|---|
| `06` | Métodos de ingestão por etapa, disponibilidade, composição real e preservação literal do gold; calcula o diagnóstico automaticamente. |
| `07` | Lexical, dense, hybrid, hybrid sem reserva lexical e hybrid sem vizinhos, com os mesmos planos/índice; calcula hits literais automaticamente. |
| `08` + `09` | Queries A/B: duplicação e classificação por si de `adequacy` e `component_coverage` (`0`, `0.5`, `1` ou vazio), com base no schema/gold; depois calcula os scores. |
| `10` | Chunks realmente indexados: fontes, páginas, texto e possível perda literal entre artefactos e índice. |

Presença literal **não comprova suporte semântico**.
O resumo gold pode não existir literalmente.
Sem verificar os PDFs, estes testes não estabelecem o melhor detector de tabelas/figuras nem comprovam todas as prioridades primary/secondary/tertiary.
Não preencher rubricas de estrutura/fidelidade ou evidência com suposições.
Alguns slots de ingestão partilham algoritmos em metadata/sections; não são três métodos independentes em todas as etapas.
Tempos de composição não representam custo completo.

## 3. Um versus dois agentes e recuperação

Fixar agora o modelo escolhido, por exemplo:

```bash
export MODEL="qwen3:30b"

./evaluation/scripts/11_single.sh
# Preencher WORK/annotations/single_a/ratings.csv.
./evaluation/scripts/04_score.sh --label single_a

./evaluation/scripts/12_dual.sh
# Preencher WORK/annotations/dual/ratings.csv.
./evaluation/scripts/04_score.sh --label dual

./evaluation/scripts/13_no_recovery.sh
# Preencher WORK/annotations/dual_no_recovery/ratings.csv.
./evaluation/scripts/04_score.sh --label dual_no_recovery

./evaluation/scripts/14_compare_conditions.sh
./evaluation/scripts/15_audit.sh
```

- `11` versus `12`: single A versus dual com resolução/adjudicação; os scores da dual também analisam acordo A/B e a sua relação com correção.
- `12` versus `13`: efeito conjunto de fallback amplo, deep scan e VLM. A condição sem recuperação conserva adjudicação, cabeçalho e retrieval adaptativo inicial.
- `14`: calcula as duas diferenças emparelhadas. Consulte `shared_controls_verified` no `comparison.json`; deve ser `true` para atribuir diferenças à alteração pretendida.
- `15`: audita estados/falhas, nulls, desacordos, flags e rastreabilidade no run dual. Para outro run: `15_audit.sh --model "qwen3:30b" --label qwen3_30b`.

Para retomar `02`, `11`, `12` ou `13` interrompido, repetir a chamada com `--resume`, conservando inputs/código/modelos.
Pode-se usar `--dry-run` em `06`, `11`, `12` e `13`.
O `03` apenas exporta classificações.
Um `02` já concluído é preservado quando se repete a chamada sem `--resume`.
Não há ciclo que execute todos os PDFs.
Os scripts nunca limpam os seus outputs ou classificações.
Uma pasta/etiqueta nova permite repetir uma experiência sem misturar resultados.

## 4. Resultados e agregação opcional

`04_score.sh` calcula accuracy completa, crédito parcial, igualdade normalizada, cobertura, acordo, flags, fallback e falhas; guarda `summary.json`, `records.csv`, resultados por campo/documento e `report.md` em `WORK/scores/ETIQUETA`.
A correção semântica depende da nossa classificação; sem ratings fica desconhecida.
Exact match é apenas igualdade normalizada.
Campos em branco não contam como respostas corretas avaliadas; reporte também a cobertura de classificação.

Depois de se repetir o protocolo para outros PDFs, podemos reunir **scores da mesma condição/modelo/etiqueta** sem executar novamente os PDFs:

```bash
./evaluation/scripts/16_aggregate.sh --work evaluation_workspace --label dual -- \
  evaluation_workspace/sample_16/scores/dual \
  evaluation_workspace/sample_17/scores/dual
```

Para a sample_16 isolada não execute `16`: a agregação só é útil após vários PDFs.
Agregar separadamente cada modelo/condição; comparar duas agregações com os mesmos PDFs através de:

```bash
docker compose exec -T app python3 -m evaluation compare \
  --scores evaluation_workspace/aggregates/single_a evaluation_workspace/aggregates/dual \
  --output evaluation_workspace/comparison_aggregated_agents
```
