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

### Placeholder

- A placeholder is a Jinja variable: `{{`, an expression, `}}`.
- The expression starts with a key and then has zero or more steps. A step is `.key`, `[index]`, `['key']`, or `["key"]`.
- A dotted key is an identifier. A quoted key is the text inside the quotes. An index is an integer from zero.
- Whitespace around the expression and around `.` and brackets is ignored. Whitespace inside a quoted key is part of the key.
- Text outside placeholders is copied. A `{` or `}` that does not open or close a placeholder is literal text.
- A placeholder that does not match these rules fails the render.
- A string is copied. A number is written as a decimal numeral. A list of strings and numbers is joined with `shuffle_tokens_join`.
- An empty string and an empty list are present and render as an empty fragment. The surrounding template text stays.
- A placeholder that resolves to `null`, a boolean, an object, or a list containing `null`, a boolean, or an object fails the render.
- A key on a value that is not an object fails the render. An index on a value that is not a list fails the render.
- A missing key or an index outside the value fails the render. A failed render fails the load of that image.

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

### Placeholder substitution

- A placeholder is a Jinja variable, and dot and index steps resolve against the JSON object. The same placeholder stays valid if the renderer later becomes Jinja. Substitution stays the renderer: a later Jinja renderer must keep the join and the failure rules below. The Jinja engine accepts conditionals and filters, writes an empty missing key, and writes the default text of a list.
- Rejected: `str.format` placeholders, `string.Template`, Mustache, and rendering with the Jinja engine.

### A list joins, and other values fail

- A list of strings and numbers is joined with `shuffle_tokens_join`, so each item is one caption segment. `null`, a boolean, and an object fail the render because they are not caption text.
- Rejected: joining with a fixed comma, and the default text of the value, which quotes a list and writes `None` or `True`.

### A missing key or index fails the load

- A missing key or an index outside the value fails the render, and that failure fails the load of that image. An empty substitution would be stored in the text-embedding cache.
- Rejected: rendering a missing key or an index outside the value as an empty string.

## Links

- [JSON](../JSON/specification.md) — retains the field context on the selected JSON object.
