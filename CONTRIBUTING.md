# Contributing to SpecMod

The working guide is [`docs/development.md`](docs/development.md) — setup, the
daily loop, the tooling, the CI jobs, and how development relates to releases.
If you are an AI coding agent, read [`AGENTS.md`](AGENTS.md) first.

This file covers the stability promise.

## The stability promise, and its exact scope

SpecMod is `0.x`: names and signatures move between minor releases without a
deprecation cycle.

**`specmod.api` is the exception**, and the only part of SpecMod that carries a
compatibility guarantee.

| | Everything else | `specmod.api` |
|---|---|---|
| Rename or remove | any minor release, no notice | one minor release of `DeprecationWarning` first |
| Change a signature | any minor release, no notice | one minor release of `DeprecationWarning` first |
| Add | freely | freely, but see below |
| Behaviour change that moves a number | called out in the changelog | called out in the changelog **and** in the warning |

"One minor release" means: if a removal is decided during `0.4.x`, the warning
ships in `0.5.0` and the removal is `0.6.0` at the earliest.

### Deprecating something in `specmod.api`

```python
warnings.warn(
    "specmod.api.old_name is deprecated and will be removed in 0.6.0; "
    "use specmod.api.new_name, which takes the same arguments.",
    DeprecationWarning,
    stacklevel=2,
)
```

The warning must:

- **Name the replacement**, or say plainly that there is none.
- **Name the release it goes in**, not "a future version".
- **`stacklevel=2`**, so the warning points at the caller's line rather than at
  SpecMod's.

Keep the old name working for the whole cycle.

### Adding to `specmod.api`

Every export is a compatibility obligation. To add one:

1. Have a caller that needs it.
2. Make it satisfy the five properties in the module docstring — path-free,
   deterministic, non-mutating, quiet, typed errors. If the underlying
   function does not, the wrapper is where that gets fixed, not the caller.
3. Add it to `EXPECTED_EXPORTS` in `tests/test_api_surface.py`.
4. Give it a docstring with `Parameters`, `Returns` and `Raises`, and a type
   annotation on everything. Both are tested.

**Do not reach around the surface.** If a downstream package needs something
`specmod.api` does not export, extend `specmod.api` in its own pull request
with the reason stated. A downstream package does not import `specmod.core` or
`specmod.fitting`.

### What is *not* promised

- **Internals.** `specmod.core`, `specmod.fitting`, `specmod.transforms`,
  `specmod.picks`, `specmod.config` and everything else may change in any
  release. Being documented is not a stability claim.
- **Numerical output.** The promise is about names and signatures; a bug fix
  can move a number, and the changelog says so. If you depend on exact values,
  pin an exact version and keep the config hash.
- **The objects the surface returns**, beyond the attributes its docstrings
  name. `SpectrumPair` gaining a field is not a breaking change.

## Everything else

Conventional Commits, `pre-commit install` before your first commit, and the
rest of the mechanics are in [`docs/development.md`](docs/development.md).
