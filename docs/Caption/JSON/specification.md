# Specification: Caption/JSON

JSON caption processing reads the raw caption and the raw short caption from a JSON index entry or a JSON sidecar, replaces that image's extra values when the JSON sidecar supplies them, and, when a caption template is set, retains the selected JSON object as the field context.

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
  NotDir{dataset path is not a directory}
  ReadIdx[AiToolkitDataset.__init__]
  Item[AiToolkitDataset._get_single_item]
  Hit{index passed and entry has caption or template}
  TakeIdx[FileItemDTO.load_caption]
  IdxShort{short caption present}
  IdxKeep[FileItemDTO.load_caption]
  IdxUse{short caption requested}
  IdxReplace[FileItemDTO.load_caption]
  Unused{index entry not used}
  Side{sidecar exists and path ends with .json}
  Parse[FileItemDTO.load_caption]
  Cap{caption present}
  TplFlat{caption template set}
  Flat[FileItemDTO.load_caption]
  FileShort{short caption present}
  FileKeep[FileItemDTO.load_caption]
  FileUse{short caption requested}
  FileReplace[FileItemDTO.load_caption]
  Trim{caption empty after trim and default set}
  ApplyCap[FileItemDTO.load_caption]
  ShortMiss{short caption unset}
  ApplyShort[FileItemDTO.load_caption]
  Cache{text embeddings cached}
  TplCache{caption template set}
  NoIdx[FileItemDTO.load_caption]
  CacheIdx[FileItemDTO.load_caption]
  NotDir -->|yes| ReadIdx
  ReadIdx --> Cache
  Cache -->|no| Item
  Cache -->|yes| TplCache
  TplCache -->|no| NoIdx
  TplCache -->|yes| CacheIdx
  NoIdx --> Side
  CacheIdx --> Hit
  Item --> Hit
  Hit -->|yes| TakeIdx
  TakeIdx --> IdxShort
  IdxShort -->|yes| IdxKeep
  IdxKeep --> IdxUse
  IdxUse -->|yes| IdxReplace
  Hit -->|no| Unused
  Unused -.-> Side
  Side -->|yes| Parse
  Parse --> Cap
  Cap -->|yes| FileShort
  Cap -->|no| TplFlat
  TplFlat -->|no| Flat
  TplFlat -->|yes| FileShort
  Flat --> FileShort
  FileShort -->|yes| FileKeep
  FileKeep --> FileUse
  FileUse -->|yes| FileReplace
  FileUse -->|no| Trim
  FileReplace --> Trim
  FileShort -->|no| Trim
  Trim -->|yes| ApplyCap
  Trim -->|no| ShortMiss
  ApplyCap --> ShortMiss
  ShortMiss -->|yes| ApplyShort
```

---

## Idea

- Read the raw caption and the raw short caption for one training image from a JSON index entry or a JSON sidecar.
- Replace that image's extra values when the JSON sidecar supplies them.
- When a caption template is set, retain the selected JSON object as the field context.
- Does not render the caption template.

## Contract

### Index

- `dataset_path` is the dataset location. When it is unset, the folder path is used.
- When that path is not a directory, `__init__` opens it as text with no encoding argument and parses one JSON value. Line endings inside strings are kept. The dataset fails to build when that value cannot be read, when it is not an object, or when it has no keys.
- Each key is a file path. The value is not validated while the index is read.
- `_get_single_item` passes the stored index into `load_caption`. When no index is stored, it passes no index.
- When text embeddings are cached and a caption template is set, `load_caption` is called with the index and the index is read. The index passed later is not read.
- When text embeddings are cached and no caption template is set, `load_caption` is called with no index before that call and sets the raw caption. The index passed later is not read.
- The index branch runs when the raw caption is unset, the index was passed, and the file path is a key. The entry is used when it has `caption`, or when a caption template is set.
- When the entry has `caption`, that value is stored as the raw caption, as it is read, including an empty string. `default_caption` is not applied.
- When a caption template is set and the entry has no `caption`, the raw caption stays unset.
- `caption_short`, when present, is stored as the raw short caption. When it is absent, the raw short caption stays unset.
- `use_short_captions` replaces the raw caption with `caption_short` when that field is present.
- The entry does not read `extra_values`. The image keeps the dataset `extra_values`.
- When a caption template is set, the entry object is retained as the field context.
- When no caption template is set, keys other than `caption` and `caption_short` are not read.
- The sidecar file is not opened when this branch runs.

### Sidecar

- These rules are the JSON sidecar branch of `FileItemDTO.load_caption`.
- This branch runs when the raw caption is unset, the index branch does not run, the sidecar file exists, and the path ends with `.json`.
- The sidecar path is the image path with the image suffix replaced by the caption suffix. See [Suffix](#suffix).
- The file is read as UTF-8 text. `\r\n`, then `\n`, then `\r`, are each replaced by one space. The text is then parsed as JSON.
- JSON that does not parse after that replacement fails the load. A file that was invalid only because of a line ending inside a string can parse after the replacement.
- `caption`, when present, is the raw caption. When it is absent and a caption template is set, the raw caption stays unset. When it is absent and no caption template is set, the raw caption is the file text after the line-ending replacement.
- `caption_short`, when present, is the raw short caption.
- `use_short_captions` replaces the raw caption with `caption_short` when that field is present. The raw short caption stays stored.
- `extra_values`, when present, replaces the image's extra values with that JSON value. When it is absent, the dataset `extra_values` remain.
- When a caption template is set, the sidecar object is retained as the field context.
- When no caption template is set, this branch reads `caption`, `caption_short`, and `extra_values`. It does not read other fields of the value.

### Defaults

- On a JSON sidecar, a raw caption that is empty after trimming is replaced by `default_caption` when `default_caption` is set.
- That check runs after `use_short_captions` has copied the short caption into the raw caption. It does not change a raw short caption that is already set.
- On a JSON sidecar, when the raw short caption is still unset, it becomes `default_caption`. `default_caption` may itself be unset.
- An index hit does not apply this section.

## Decisions

### Index before sidecar

- When `load_caption` receives the index, the entry is the only caption source when it has `caption`, or when a caption template is set.
- The index is the dataset caption list, so that call does not also read a sidecar.
- Rejected: merging an index entry with a sidecar, and preferring the sidecar over the index on the call that receives the index.

### Extra values only from a JSON sidecar

- Only a JSON sidecar may replace the image's extra values.
- Extra values are a per-image override stored beside the image. The index stores captions.
- Rejected: reading `extra_values` from an index entry.

### An index hit does not fill a missing short caption

- An index entry that has `caption` leaves a missing `caption_short` unset.
- On a JSON sidecar, a missing short caption becomes `default_caption`.
- Rejected: filling a missing short caption from `default_caption` on an index hit.

### A missing caption field

- When no caption template is set, `\r\n`, then `\n`, then `\r`, are each replaced by one space before parsing, and a missing `caption` field leaves that flattened text as the raw caption.
- When a caption template is set, a missing `caption` field leaves the raw caption unset.
- The field is optional. Its absence does not mean an empty caption.
- Rejected: treating a missing `caption` field as an empty caption, keeping the original line endings, and using the flattened file text as the raw caption when a caption template is set.

### Field context is the selected object

- When a caption template is set, the JSON object selected as the caption source is kept as the field context.
- `caption`, `caption_short`, and `extra_values` keep the meaning in this contract. An index entry still does not apply `extra_values`.
- Other keys are kept only when a caption template is set.
- Rejected: reading other keys when no caption template is set.

### The cache call reads the index when a template is set

- When a caption template is set, the text-embedding cache call passes the index, so the field context is loaded before the caption is rendered.
- The index passed after that call is not read.
- Rejected: caching from a call that passes no index while a caption template is set.

## Suffix

- The caption suffix is `caption_ext`. The default is `.txt`.
- A non-empty suffix with no leading dot is stored with a dot added.
- `caption_type`, when set, replaces the suffix with the given text and does not add a dot.
- Object parsing applies when the sidecar path ends with `.json`.
- `caption_ext` of `json` is stored as `.json`, so the sidecar is parsed as JSON. `caption_type` of `json` is stored as `json`, so the path does not end with `.json` and this document's JSON sidecar branch does not run.

## Links

- [Render](../Render/specification.md) — renders the dataset caption template into the raw caption.
