# Specification: Caption/Render

Render turns the dataset caption template and the per-image field context into the raw caption string.

> [!WARNING]
> This diagram is the reference. The code is planned to be brought in line with it. When changing the code, do not change this diagram to match the current implementation.

```mermaid
---
config:
  layout: elk
  elk:
    nodePlacementStrategy: SIMPLE
---
flowchart TD
  Tpl{caption template set}
  Short{short caption requested and present}
  Leave[FileItemDTO.render_caption]
  Apply[FileItemDTO.render_caption]
  Tpl -->|no| Leave
  Tpl -->|yes| Short
  Short -->|yes| Leave
  Short -->|no| Apply
```

---

## Idea

- Replace the raw caption with the rendered dataset template before token dropout, token shuffle, trigger injection, and text-embedding caching.
- The value that reaches the tokenizer and the text encoder is plain text.
- Does not read JSON, does not choose the caption source, and does not encode text.
- Does not choose the render engine, conditional template text, or the result of a missing key or index.

## Contract

### Template

- `caption_template` is a dataset setting, on the same entry as the folder path.
- When `caption_template` is unset, the raw caption stays as stored.

### Render

- The field context is the JSON object already selected for the image.
- When `caption_template` is set and the short caption was not requested, the template is rendered against that object and the result replaces the raw caption.
- The result is plain text.
- When a short caption is requested and present, the raw caption stays the short caption. No template is applied to it.
- Token dropout, token shuffle, trigger injection, and text-embedding caching run on this string.

## Decisions

### The template replaces the raw caption

- When `caption_template` is set and the short caption was not requested, the rendered string is the raw caption, including when the JSON object has its own `caption` string.
- Rejected: appending the template to the stored caption, and rendering only when the JSON object has no `caption`.

### One template for the dataset

- `caption_template` is one string for every image in the dataset.
- Rejected: a per-image template in the JSON object.

### The short caption stays a stored string

- A requested short caption is not passed through `caption_template`.
- Rejected: a second template for the short caption.

### Render before caption edits and the text cache

- Token dropout, token shuffle, trigger injection, and the text-embedding cache see the rendered string.
- Rejected: rendering after those edits, and rendering only when the tokenizer is called.

## Open questions

- Which engine renders the template, and which placeholder syntax it accepts.
- Whether the template may contain if/then/else.
- What happens when a referenced key is absent or an index is outside the value.

## Links

- [JSON](../JSON/specification.md) — retains the field context on the selected JSON object.
