# Token and latency logs

One JSON object per LLM call, written by the pipeline's Ollama client during the
runs behind the paper. Gzipped; `zcat file.jsonl.gz` to read.

## Schema

| field | meaning |
|---|---|
| `ts` | Unix timestamp of call completion |
| `kind` | `chat` or `embed` |
| `model` | Ollama model tag (`qwen3:14b`, `gemma4:31b`, `nomic-embed-text`) |
| `stage` | pipeline stage, when the caller set one |
| `prompt_tokens` | input tokens reported by Ollama |
| `completion_tokens` | output tokens reported by Ollama |
| `seconds` | wall-clock latency of the call |

No prompt or response text is recorded — these files are counters only.

## Which file is which

- `tokens_c8*` / `c8d_clean_*` — Study 1, agent-memory corpus
- `tokens_*scm*` — Study 2, supply chain management corpus
- `tok_anchor0*` / `tok_recon0*` — A4/A5 threshold sweeps (`_build` = index build, `_bench` = query time)
- `*_query_*`, `*_bench*` — query-time only; all others include extraction

Raw uncompressed `.log` stdout files are not published: they are progress spam plus
library warnings, and carry no measurement the `.jsonl` files lack.
