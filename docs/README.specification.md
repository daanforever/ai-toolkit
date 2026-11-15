# Specification

Before changing this file, read it completely, from this title through the last line. Do not edit it from a partial read.

A specification file describes the target of one Activity: its diagram and its behavior.

A Package is a folder that groups Activities. It is not an Activity. It has no `specification.md` and no `implementation.md`.

An Activity is behavior drawn as a flowchart. The file is `docs/{Package}/{Activity}/specification.md`. The Activity that owns the behavior has one implementation file, `docs/{Package}/{Activity}/implementation.md`, in the same folder. An Activity owned by another lives in a subfolder, `docs/{Package}/{Activity}/{OwnedActivity}/specification.md`, and has no implementation file of its own. Behavior of another Activity stays in that Activity's specification file. The specification is the reference. What is in the tree and what remains are in the [Implementation](README.implementation.md) file of the Activity that owns the behavior.

## Rules

1. Write in English.
2. (SSoT) Each file describes what belongs to it and does not detail what belongs to other files.
3. A mentioned class, module, or component gets one link in Links to that whole Activity, even when the file does not exist yet. Mentioned as a whole, the link is its short description. Mentioned calling this Activity or called from it, the link is its specification file. `Cache` and the `Cache/` folder are one Activity, so the link is [Cache](../Cache/specification.md) (`docs/{Package}/Cache/specification.md`), a specification file whose folder holds Activities it owns. No links to methods. The implementation line is rule 5, not a second link to the Activity.
4. When editing an existing specification file that breaks these rules or the structure described here, tell the user, describe the violation, and wait for their decision.
5. A specification file owns the target behavior. The implementation file of the owning Activity does not copy it. When an implementation file exists, Links has one line to it.
6. Put artifacts (commands, URLs, exact error strings, file paths, sample values) inline in backticks, in the section they belong to. Contract does not contain them.

## File

Path: `docs/{Package}/{Activity}/specification.md`

An owned Activity: `docs/{Package}/{Activity}/{OwnedActivity}/specification.md`

This sentence goes before the diagram, unchanged:

```markdown
> [!WARNING]
> This diagram is the reference. The code is planned to be brought in line with it. When changing the code, do not change this diagram to match the current implementation.
```

Structure described in the [Template](#template).

## Diagram

A Mermaid `flowchart TD` opened with this header:

```mermaid
---
config:
  layout: elk
  elk:
    nodePlacementStrategy: SIMPLE
---
flowchart TD
```

A node label names the type and the method (`Cache.load`, `Trainer.step`). A call into another Activity is one node. That Activity's branches are not a subgraph here.

A `---` follows the diagram. No further `---` between sections.

## Body

Sections, in this order. Omit a section this specification does not have. Keep a section already in the file that is not listed here.

### Idea

What the step is for, as short bullets. Also what it does not cover, when the diagram does not show it (for example `Cache` does not run the optimizer and does not write samples).

The text does not repeat who calls the step or where it branches (`Cache.is_warm`, for example): the diagram shows that. A fact about a caller or a branch that the diagram cannot show goes here or to a named section.

### Contract

The target behavior that the diagram does not show: state, rules per part of the process, planned config keys. Subsections are named after parts of the process (for example `Load`, `Step`, `Save`). Write it as the target, not as what the tree does. A subsection that is already implemented stays here. The implementation file links to that part and records only paths, identifiers, values, and deviations. Contract does not contain artifacts (rule 6).

### Decisions

Optional. Choices already made that a reader could question or propose again. One subsection per decision: the choice, why in one or two lines, and the alternatives that were rejected. A decision that is only in force while the work lasts (an open task) goes to the `## 2. To do` of the implementation file.

### Open questions

Unanswered questions stay here until they are decided.

### Other sections

Other sections may follow, as many as needed.

## Links

One link per line, to a specification file, an implementation file, or a short description. What to link is rules 3 and 5. This section is always last.

From `docs/{Package}/{Activity}/specification.md`, a specification in the same Package is `../{OtherActivity}/specification.md`, a specification in another Package is `../../{OtherPackage}/{OtherActivity}/specification.md`, this Activity's implementation is `implementation.md`, and a short description is `../../{Name}.md`. `{Name}` is the short description file's name.

An owned Activity links to the implementation file of the Activity that owns the behavior: `../implementation.md`. A further owned Activity is a folder inside that owned Activity, has `specification.md` only, and links up to that same implementation file.

Sample, as written in `docs/Harbor/Ledger/specification.md`. The names are invented.

- [Pilot](../../Pilot.md) — decides. Short description.
- [Wharf](../../Ingress/Wharf/specification.md) — performs the step. Specification file.
- [Ledger](implementation.md) — what is in the tree, to do, limits. Implementation file.

## Template

````markdown
# Specification: {Package} / {Activity}

Name the process or entity and what it does.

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
```

---

## Idea

- What the step is for.

## Contract

...

## Decisions

### {Decision}

- The choice, why, and the rejected alternatives.

## Open questions

- {Unanswered question.}

## Links

- [{Name}](../../{Name}.md)
- [{Activity}](implementation.md)
````
