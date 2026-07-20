# pi-oracle

Consult named "oracle" models from within a pi session. You drive with a fast
model (e.g. `gpt-5.6-sol-medium`); when the going gets hard, the agent calls
the `oracle` tool and a stronger model (e.g. `gpt-5.6-sol-xhigh`) answers a
single, self-contained question. Oracles are named, so you can have several:
`oracle`, `yoda`, `gandalf`, …

## How it works

- The extension registers an `oracle` tool. The agent calls it with a
  self-contained `query`, an optional oracle name, and optional `files` to
  attach as context.
- The extension makes **one stateless API call** to the configured model via
  pi's model registry (your existing providers, API keys, and OAuth logins are
  reused — no separate config for credentials).
- The oracle has no tools and no session access; it just answers. Its reply is
  returned to the calling agent as the tool result.

## Install

```bash
ln -s /Users/soikat/code/pi-extensions/pi-oracle ~/.pi/agent/extensions/pi-oracle
```

Then configure oracles and `/reload` (or restart pi).

## Configuration

Global config: `~/.pi/agent/oracles.json`
Project config (optional, trusted projects only): `.pi/oracles.json` —
merged over the global config.

```json
{
  "default": "oracle",
  "oracles": {
    "oracle": {
      "model": "openai/gpt-5.6-sol-xhigh",
      "description": "Deep consultation on hard problems",
      "reasoning": "high"
    },
    "yoda": {
      "model": "moonshotai/kimi-k3-max",
      "description": "Wisdom, young padawan",
      "systemPrompt": "You are Yoda..."
    }
  }
}
```

Per-oracle fields:

| Field | Required | Description |
|-------|----------|-------------|
| `model` | yes | `provider/model-id` (or bare `model-id` if unique). Must match `pi --list-models`. |
| `description` | no | Shown in the tool description and `/oracles`. |
| `reasoning` | no | `minimal` \| `low` \| `medium` \| `high` \| `xhigh` \| `max` for reasoning models. |
| `systemPrompt` | no | Override the default oracle persona. |
| `maxTokens`, `temperature` | no | Generation overrides. |

Config is re-read on every consultation, so edits apply immediately — no
`/reload` needed. You can also manage oracles from inside pi:

- `/oracle-add yoda moonshotai/kimi-k3-max Wisdom, young padawan`
- `/oracle-remove yoda`
- `/oracles` — list oracles and pick the session default

## Usage

Just ask:

> Consult the oracle: should the session store use optimistic or pessimistic
> locking here? Attach src/store.ts.

The agent calls `oracle` with a self-contained query and the file attached.
To pick a specific oracle: *"ask yoda whether this API design is sound"*.

## Notes

- The oracle call streams: you see the answer build up live in the tool
  result; `Ctrl+O` expands the full rendered answer with token/cost stats.
- Esc aborts the oracle call along with the agent turn.
- Attachments are capped (32 KB/file, 128 KB total) to keep oracle prompts
  sane.
