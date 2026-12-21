# Changelog

All notable changes to this project will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
### Added
- `NoAddr` provenance.
- `$schema` and `description` root keys.
- `associateWithStandardSerialization` and `outputConfidence` keywords.
- `unknown:` values and global declarations; `conf:` values.

### Changed
- External files have one key per kind: the root-level `external` imports packages (root files with a `name`, or their names) and may exclude or selectively import names (`exclude`, `import`, with the closure of what is needed); `external:` inside `concepts` and inside `instances` lists plain concept/instance files. `concepts` and `instances` may be strings, representing the path of an external file. A package's files are also looked up in its `metadata.rootDirectory`. The `external` inside `concepts` is now `external:`.
- A Function argument's access and provenance may be written in either order.
- A Function result's provenance is `Addr` or `NoAddr` (default).
- Argument default values must satisfy the argument's provenance and access.
- `CustomFunction` interface arguments and their default values follow the Function rules.
- A relative path of an `external` file or a concept's `data` file is looked up next to the file naming it first, then in the root directory (as in ConceptLibrary).

### Fixed
- Unknown root keys, instances-only external files, duplicate globals across files, nested external paths.
- A child defined before its parent.
- A `CustomFunction` with default argument values crashed the checker.

## [0.1.0] - 2026-06-05
### Added
- Initial project structure.
- JSON parser producing an immutable internal model (using `frozendict`).
- Syntax validator: identifier naming rules.
- Semantic validator: undefined parents, duplicate names, cycle detection.
- Naive C++ code-generation backend
- `concept-hierarchy compile` CLI command.
- Python 3.7–3.12 compatibility.
