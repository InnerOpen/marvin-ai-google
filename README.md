# marvin-ai-google

Google Gemini for [Marvin](https://github.com/InnerOpen/marvin), as an AI provider plugin. It talks to the
Gemini API through the unified **`google-genai`** SDK and supports chat, vision, structured output (Gemini's native JSON-schema mode),
**tool calling** (function declarations), and embeddings.

## Install

This plugin is baked into the Marvin backend image (the `plugins` group in Marvin's `pyproject.toml`, pinned
to a release tag), so there is nothing to install. Only a platform admin changes what the image holds; every
workspace can then pick the provider in **Settings → AI**. To change the version, move the pin in Marvin.
An entry in the chart's `plugins.packages` for a package the image already has is dropped in favour of the
image's copy.

It registers in the `marvin.ai_providers` entry-point group under the slug `google`. Marvin core ships no AI
provider of its own. **Admin → Plugins** lists `marvin-ai-google` with kind *AI provider*.

## Settings

| Setting | |
|---|---|
| `GOOGLE_API_KEY` | secret, masked; a workspace in *workspace* credential mode uses its own key |
| `GOOGLE_BASE_URL` | optional endpoint override (a proxy or gateway); a workspace's provider row sets its own `base_url`. Redirects from a base URL aren't followed, so give its final address |

A key whose Google Cloud project has no billing is rationed: the full-size flash models (`gemini-3.8-flash`, `-3.7-`) answer
503 "high demand" and the 2.5 line 404 "no longer available to new users", while the lite tiers (`gemini-3.5-flash-lite`,
`gemini-flash-lite-latest`) answer. Enable billing on the project to use the full models; the key stays the same.

The default chat model is `gemini-3.8-flash` and the default embedding model `gemini-embedding-001`
(3072 dimensions by default). The model list comes from the API (models that can generate content, minus
embedding, image, speech and live variants).

## Behaviour worth knowing

- **Thinking tokens** are counted as completion tokens, since Gemini bills them as output. Leave
  `max_tokens` unset (or generous) for thinking models: their thinking counts against the limit.
- **Tool calling on Gemini 3**: the model's thought signatures are kept in memory (per process, by call
  id) and sent back with the call. A run resumed in another process loses them, and Gemini 3 may refuse
  that conversation. Gemini 2.5 doesn't need them.
- A prompt Gemini blocks (safety) raises an error naming the reason.

## Prices

`prices.py` holds Google's standard-tier prices per model (USD per million tokens), from LiteLLM's price
list. A snapshot id (`gemini-2.5-flash-001`) takes its base id's price; a model that isn't listed has no
estimate, and Marvin shows the run as unpriced rather than free. A new price is a release of this package,
not of Marvin.

**Prompt caching.** Gemini caches a repeated prompt prefix on its own (implicit caching) and bills the cached part
at a tenth of the input rate. The usage reports it (`cached_prompt_tokens`, from `cachedContentTokenCount`) and
every chat-model price here carries the cached rate, so Marvin's estimate matches the bill.

## Develop

```sh
uv run --extra dev pytest -q
uv run --extra dev ruff check . && uv run --extra dev ruff format --check .
```

The tests never call Google. `tests/fake_server.py` is a fake Gemini server behind `httpx.MockTransport`,
so requests and answers still go through the `google-genai` SDK's own encoding and parsing; the SDK's
conformance kit (`marvin_integration_sdk.ai.testing`) runs over it. `tests/test_live.py` makes one real
call when `GOOGLE_API_KEY` is set.
