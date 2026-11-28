# Geração multi-LLM de requisitos com modelos locais — replicação

Replicação, com modelos abertos pequenos executados localmente via [Ollama](https://ollama.com), de duas
perguntas de pesquisa do artigo:

> H. Curto, L. Semini e H. T. Marques-Neto. *Using Distinct LLMs to Generate an Initial Software Functional
> Requirements List in Multiple Interactions.* RAISE '26. doi: [10.1145/3786174.3788352](https://doi.org/10.1145/3786174.3788352)

O método original usa cinco LLMs comerciais para gerar listas de requisitos funcionais a partir de uma
descrição curta do sistema. Um prompt **Unifier** consolida essas listas e um prompt **Improver** as refina.
Esta replicação troca os modelos comerciais por modelos de 4 a 8B parâmetros, quantizados em 4 bits e
executados numa GPU de 6 GB (GTX 1660 Super). Mantêm-se os prompts, os dados e a métrica.

| RQ | Pergunta | Resposta com modelos locais |
|---|---|---|
| RQ1 | Uma rodada multi-LLM supera um único LLM? | O multi-LLM tem **recall maior** que qualquer LLM isolado em todos os conjuntos, mas **F1 menor** que o do melhor deles (mesmo padrão do original). |
| RQ3 | O Improver melhora a lista na 1ª rodada? | **Não.** O F1 praticamente não muda (+0,01 em média): o Improver encurta a lista, perde recall e ganha um pouco de precisão. |

## Modelos

| Papel no original | Modelo original | Modelo local (Ollama) |
|---|---|---|
| claude | Claude Sonnet 4 | `phi4-mini` |
| google | Gemini 2.5 Flash | `gemma3:4b` |
| llama | Llama 3.1 8B | `llama3.1:8b` |
| mistral | Mistral | `mistral:7b` |
| openai (também Unifier e Improver) | GPT-5-mini | `qwen3:8b` (thinking desligado) |

## Estrutura

```
config/      models.yaml (papel -> modelo Ollama, temperaturas) e experiments.yaml (experimentos, avaliação)
data/        overview/<DS>.txt (descrição do sistema) e gt/<DS>.csv (gabarito), do artefato original
src/reqgen/  prompts (verbatim do original), pipeline, cliente Ollama, limpeza, embeddings, pareamento
scripts/     00_check_env -> 01_run_pipeline -> 02_evaluate -> 03_make_tables
runs/        saídas brutas da execução principal: rq1_rq3/<DS>/seed<k>/
results/     reference/ (Tabelas 8 e 9 do original), metrics/ (por execução e por τ), tables/ (RQ1 e RQ3)
notebooks/   comparação entre o original e a replicação local
```

Cada pasta em `runs/rq1_rq3/<DS>/seed<k>/` contém:
- `calls.jsonl`: todas as chamadas aos LLMs (prompt, resposta, tokens, tempo);
- `llm_round.csv`, `unified.csv` e `improved.csv`: listas de cada LLM, do Unifier e do Improver;
- `line_stats.csv`: linhas emitidas, descartadas e duplicadas por chamada;
- `meta.json`: modelos, digests e parâmetros.

## Como reproduzir

### 1. Ambiente

Ollama com as variáveis abaixo (`sudo systemctl edit ollama`), para caber em 6 GB de VRAM:

```ini
[Service]
Environment="OLLAMA_FLASH_ATTENTION=1"
Environment="OLLAMA_KV_CACHE_TYPE=q8_0"
Environment="OLLAMA_MAX_LOADED_MODELS=1"
Environment="OLLAMA_NUM_PARALLEL=1"
```

```bash
ollama pull phi4-mini && ollama pull gemma3:4b && ollama pull llama3.1:8b \
  && ollama pull mistral:7b && ollama pull qwen3:8b

python3 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt

echo "OPENAI_API_KEY=..." > .env     # usado só no embedding da avaliação
python scripts/00_check_env.py
```

### 2. Execução

```bash
# teste rápido (CWS, uma semente)
python scripts/01_run_pipeline.py --exp smoke

# execução principal: 5 conjuntos x 3 sementes (~8 h na GTX 1660 Super)
python scripts/01_run_pipeline.py --exp rq1_rq3

# avaliação e tabelas
python scripts/02_evaluate.py --exp rq1_rq3
python scripts/03_make_tables.py --exp rq1_rq3
```

As execuções podem ser retomadas: as respostas já obtidas ficam em `calls.jsonl` e são reaproveitadas
quando o comando é rodado de novo. Para refazer só a avaliação, não é preciso Ollama, porque as saídas dos
LLMs já estão em `runs/`.

## Avaliação

Mesma métrica do original: `Sim_avg` é a média dos cossenos de BERT-base (`[CLS]`), RoBERTa-base (média
dos tokens, incluindo o *padding*, como no código original) e OpenAI `text-embedding-3-large`. Pares com
`Sim_avg ≥ τ = 0,80` são candidatos e o algoritmo húngaro faz o pareamento um-para-um nas duas direções. Os
acertos dão precisão, recall e F1. `results/metrics/` também traz os valores para τ ∈ {0,70; 0,75; 0,80; 0,85}.

## Desvios em relação ao original

| Item | Original | Aqui |
|---|---|---|
| Modelos | APIs comerciais | Modelos locais Q4 de 4–8B |
| Rodadas | até 5 | 1 (limite de contexto e memória) |
| Execuções | 1 por configuração | 3 sementes por configuração |
| Limpeza das respostas | apenas separa em linhas | remove preâmbulos, numeração, *markdown* e linhas repetidas |
| Limite de saída | fixo | proporcional ao número de requisitos pedido (70 tokens/linha), contra laços de repetição |
| Unifier/Improver | GPT-5-mini | `qwen3:8b`; o `qwen2.5:7b` foi descartado por copiar a entrada sem consolidar |
| Contexto | — | `num_ctx` calculado por chamada (prompt × 1,3 + saída, máx. 32k) |

## Créditos

Os prompts, as descrições dos sistemas e os gabaritos vêm do artefato do artigo original
([Zenodo, doi:10.5281/zenodo.17501425](https://doi.org/10.5281/zenodo.17501425)). Três dos conjuntos (CWS,
HOM e LIS) vêm do dataset [PURE](https://doi.org/10.1109/RE.2017.29).

Foram utilizadas LLMs para criação dos scripts e dos notebooks utilizados para interpretação dos dados obtidos no experimento
