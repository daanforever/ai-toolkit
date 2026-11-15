# Implementation

An implementation file describes the state of one Activity in the tree: what is done, what remains, and its limits and known issues. The target behavior is not here. It is in the [Specification](README.specification.md). The specification file and the implementation file of an Activity are the two handoff documents for continuing work on it. A reader must be able to resume work from those two files alone. An owned Activity has no implementation file of its own.

## Rules

1. Write in English.
2. One owning Activity per file: `docs/{Package}/{Activity}/implementation.md`. `{Package}` and `{Activity}` are defined in the [Specification](README.specification.md). The folder name is the Activity name. When the Activity has a specification file, that file is `specification.md` in the same folder. An Activity owned by another does not get its own implementation file.
3. Target behavior (diagram, Idea, Contract, Decisions, Open questions, planned config keys) is written only in the specification file. This file does not copy it. It links to it.
4. `## 1. Done` describes the tree, not the target. Where the tree matches the specification, replace the text with a link to that part (`specification.md#{section}`, or `{OwnedActivity}/specification.md#{section}` for an owned Activity) and keep only what the specification lacks: file paths, identifiers, values, deviations from the specification.
5. An Activity with no specification file has no target document. Then `## 1. Done` owns the behavior of the Activity, and the intro has no target link and no status sentence.
6. Write only facts that affect continuing the work: state, limits, open tasks, reusable artifacts. No background, motivation, history, or filler. Tests stay in the test files. This file does not record them.
7. Use short declarative sentences. Prefer bullets and tables over prose.
8. Each fact lives in exactly one section (SSoT). Refer to other sections by name instead of repeating them.
9. Keep the file current. When the tree changes, edit the existing entry. Remove entries that are no longer true. Do not append change logs.
10. Every clarification is a contract. Write the question and its answer, and every decision, into the section the fact belongs to. A decision about target behavior goes to the `## Decisions` section of the specification file. An open decision about the work goes to `## 2. To do`. When that work is done, delete the decision with the to-do item. An unanswered question about the target stays in `## Open questions` of the specification file and does not go to `## 2. To do`.
11. Keep `## 1. Done`, `## 2. To do`, and `## 3. Notes for continuing` in this order, under these names and numbers. Omit a section this file does not have. Keep a section already in the file that is not listed here. Other sections may follow, as many as needed.
12. Put artifacts (commands, URLs, exact error strings, file paths, sample values) inline in backticks, in the section they belong to.
13. When editing an existing implementation file that breaks these rules or the structure described here, tell the user, describe the violation, and wait for their decision.

## Structure

Sections, top to bottom:

| Section | Contains | Does not contain |
| --- | --- | --- |
| Intro | What is in the tree for the Activity, the link to the specification file when it exists, the status sentence while a specification exists and the tree has not matched all of it, the plan rule | Details covered below |
| `## 1. Done` | Behavior already in the tree (rule 4). A subsection name matches the linked specification section. When there is no specification, the subsection names the behavior itself (rule 5) | Unimplemented specification, task list, tests |
| `## 2. To do` | Unimplemented items and open decisions, one bullet per item, one line each | Done items, ideas without a concrete task |
| `## 3. Notes for continuing` | Subsections `### Limits`, `### Known issue` | Behavior already described in `## 1. Done` or in the specification |

- `### Limits`: accepted constraints.
- `### Known issue`: confirmed defects with the exact error text. Write `None.` when there are none.

## Plan Rule

Every plan based on an Activity starts with a first item that reads the specification file (`docs/{Package}/{Activity}/specification.md`, when it exists), the owned Activity files in its subfolders when those folders exist, and this file (`docs/{Package}/{Activity}/implementation.md`) before any other step.

## Lifecycle

1. When the Activity has a specification file, write the target behavior there. When it does not, follow rule 5.
2. When behavior is implemented, edit `## 1. Done` to match the tree (rule 4) and delete the matching `## 2. To do` item.
3. When the tree matches the whole specification, delete the status sentence in the intro.
4. Remove a `### Known issue` entry once the defect is fixed.

## Template

When the Activity has no specification file, follow rule 5.

````markdown
# Implementation: {Activity}

{One or two sentences: what the Activity is in the tree. Target behavior: [{Activity}](specification.md).}

Status: {one sentence: which part of the specification is in the tree.}

Every plan based on this Activity must start with a first item that requires reading the specification file (`docs/{Package}/{Activity}/specification.md`), the owned Activity files in its subfolders when those folders exist, and this file (`docs/{Package}/{Activity}/implementation.md`) before any other step.

## 1. Done

### {Subsection}

- {Fact about the tree, one per bullet.}

## 2. To do

- {Unimplemented item, one line.}

## 3. Notes for continuing

### Limits

- {Accepted constraint.}

### Known issue

- None.
````
