# Docs

A Package is a folder that groups Activities. It is not an Activity. It has no `specification.md` and no `implementation.md`.

An Activity is behavior drawn as a flowchart. It lives in `docs/{Package}/{Activity}/`. Its `specification.md` is the target. The Activity that owns the behavior has one `implementation.md` in that same folder. An Activity owned by another lives in a subfolder and has `specification.md` only.

`specification.md` and `implementation.md` are the handoff for continuing work on that Activity. A reader must be able to resume work from those two files alone.

- [Specification](README.specification.md) — rules for `specification.md`. It holds the target: the diagram and the behavior. It is the reference. The code is brought in line with it.
- [Implementation](README.implementation.md) — rules for `implementation.md`. It holds the state of the tree: what is done, what remains, limits, and known issues. It does not copy the target. It links to the specification.
