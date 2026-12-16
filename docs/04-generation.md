# Stage 4 — Generation

Code: [`generate.py`](../src/hnrag/generate.py), [`llm.py`](../src/hnrag/llm.py), [`pipeline.py`](../src/hnrag/pipeline.py)
Command: `hnrag search "compilers" [--provider ollama|anthropic|openai|gemini|none] [--json]`

## What the generator produces

```json
{
  "summary": "2-3 sentences on what HN commenters generally suggest",
  "recommendations": [
    {"title": "Crafting Interpreters", "author": "Robert Nystrom", "type": "book",
     "why": "Hands-on: you build two interpreters; commenters suggest it before the Dragon Book.",
     "sources": [1, 4], "grounded": true}
  ]
}
```

`sources` are positions in the retrieved list, so every recommendation links
back to the HN comments it came from. The pipeline then adds, for the UI:
`corpus_mentions` (how many comments in the whole index name it), `threads`
(which discussions) and `url` when a commenter linked it.

## Two generators, one shape

### `LLMGenerator` (default)

The prompt (`SYSTEM_PROMPT`, `USER_TEMPLATE`) gives the model the topic and the
retrieved comments numbered `[1]…[k]`, each with its thread title, and asks for
JSON. The rules that matter for a recommender:

- recommend **only** resources named in the comments, never from the model's own
  knowledge (this is what the Ragas faithfulness metric checks);
- cite the comment numbers for each one;
- "why" paraphrases what commenters said, caveats included.

The output is then **validated** without trusting the model:

1. JSON is extracted even if the model wraps it in a code fence or chatter.
2. Citations outside `1..k` are dropped; a recommendation with no valid citation
   is dropped, because it cannot be traced to HN.
3. `type` is forced into the known set.
4. `grounded` is a non-LLM check that the title (or ≥75% of its words) appears
   in at least one cited comment. The UI marks ungrounded items, and the eval
   reports the grounded rate.

If the LLM call fails (Ollama not running, no key, bad JSON), the pipeline falls
back to the extractive generator and returns a `warning` the UI shows.

### `ExtractiveGenerator` (`HNRAG_LLM_PROVIDER=none`)

No model at all. It collects the resources tagged in stage 2 from the retrieved
chunks and ranks them by `Σ (1/position + 0.5)`: mentioned often, and mentioned
high up, wins. "why" is the sentence from the first comment that names it. It
is the baseline in the eval and a safe fallback.

## Providers

| `HNRAG_LLM_PROVIDER` | Default `HNRAG_LLM_MODEL` | Needs |
|---|---|---|
| `ollama` (default) | `qwen2.5:7b` | `ollama serve` and `ollama pull qwen2.5:7b` (~4.7 GB; comfortable on a 16 GB M4 Air) |
| `anthropic` | `claude-opus-5-5` | `ANTHROPIC_API_KEY` |
| `openai` | `gpt-4o-mini` | `OPENAI_API_KEY` |
| `gemini` | `gemini-3.8-flash` | `GEMINI_API_KEY` (Google's OpenAI-compatible endpoint) |
| `none` | – | nothing |

Ollama runs with `format: json` and an 8k context, enough for 8 comments. Any
model name your provider accepts works in `HNRAG_LLM_MODEL`.

## `answer` text

`render_answer()` turns the JSON into a short plain-text answer (summary plus a
numbered list). That text is the `response` the Ragas generator metrics score
in stage 6.