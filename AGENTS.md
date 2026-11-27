# Development Rules — Notimático (cocha-ai)

Best practices when implementing the backlog stories (`.opencode/plan-backlog.md`).
Goal: **readable, testable, low-coupling** code, **without unnecessary complexity**.
When a rule and simplicity conflict, simplicity wins and the tradeoff is documented.

## Language conventions
- **Code** (identifiers, comments, docstrings): always in **English**.
- **User-facing text** (UI, chat answers, messages shown to the user): **Spanish**.
- **Commit messages** (Conventional Commits): always in **English**.

## Mandatory
- **Object-oriented programming (OOP).** Domain logic is structured as objects with a
  clear responsibility (e.g. `Article`, `Chunk`, `Retriever`, `RagMode`). API/UI glue
  may be more direct, but the domain is not written procedurally.

## Suggested (apply whenever possible, avoiding unnecessary complexity)
- **SOLID.**
  - **S**RP — one class, one reason to change.
  - **O**CP — open for extension, closed for modification.
  - **L**SP — a subclass is interchangeable with its superclass.
  - **I**SP — specific interfaces, no "kitchen sink".
  - **D**IP — depend on abstractions, not on concrete details.
  → Apply when it **reduces coupling**. Don't create hierarchies, factories, or
    abstractions out of inertia: if an interface has a single implementor and no
    others are expected, it probably isn't needed.
- **Clean Code.** Names that reveal intent, small functions that do one thing,
  little nesting, no magic constants, and comments that explain the *why* (not the
  *what*). → Prioritize readability; don't refactor for the sake of refactoring.
- **Self-descriptive code.** Avoid excessive comments. Good names and small methods
  should make the code readable on its own; only comment on a non-obvious *why*
  (a constraint, a workaround, a rationale).

## Recommended (relaxed: not strict, but desirable)
- **Object Calisthenics** — ref:
  <https://keyvanakbary.com/object-calisthenics-mejora-tu-diseno-orientado-a-objetos/>.
  These are guidelines to improve **encapsulation** and **polymorphism**. Apply them
  in a relaxed way; breaking a rule is fine if it improves readability or simplicity:
  1. **One level of indentation per method** (small methods, ~5 lines).
  2. **Avoid `else`** (prefer `if … return` or polymorphism).
  3. **Wrap primitives** (domain objects with meaning: `Verdict`, `ChunkId`).
  4. **First-class collections** (one class per collection, with its behavior).
  5. **Law of Demeter** (don't chain `a.b.c`; let the object ask for you).
  6. **Don't abbreviate** (full names; 1–2 word methods).
  7. **Small entities** (~50 lines per class).
  8. **Avoid more than 2 instance attributes** per class.
  9. **Avoid getters/setters and public attributes** ("tell, don't ask").
  10. **Stateful classes; avoid static methods / utility classes.**
