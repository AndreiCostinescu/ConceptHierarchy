![Logo](Logo.png) 
# ConceptHierarchy

[![CI](https://github.com/AndreiCostinescu/ConceptHierarchy/actions/workflows/ci.yml/badge.svg)](https://github.com/AndreiCostinescu/ConceptHierarchy/actions/workflows/ci.yml)
[![Lint](https://github.com/AndreiCostinescu/ConceptHierarchy/actions/workflows/lint.yml/badge.svg)](https://github.com/AndreiCostinescu/ConceptHierarchy/actions/workflows/lint.yml)

**ConceptHierarchy** is the compiler for the Concept Hierarchy knowledge programming language.

It takes a JSON definition of a concept hierarchy, validates its syntax and
semantics, and generates an implementation in a target programming language
(currently **C++**).

## Installation

```bash
pip install ConceptHierarchy
```

## Quick start

1. Write a hierarchy definition in JSON:

```json
{
    "Concept": {},
    "Animal": {
        "directParents": ["Concept"],
        "data": {
            "properties": {
                "age": "Integer",
                "name": "String"
            }
        }
    },
    "Dog": {
        "directParents": ["Animal"],
        "data": {
            "properties": {
                "breed": "String"
            }
        }
    },
    "ValueDomain": {
        "directParents": ["Concept"],
        "data": {
            "abstract": true
        }
    },
    "Integer": {
        "directParents": ["ValueDomain"],
        "data": {
            "instantiation": "integer"
        }
    },
    "String": {
        "directParents": ["ValueDomain"],
        "data": {
            "instantiation": "string"
        }
    }
}
```

2. Compile it:

```bash
concept-hierarchy compile animal_kingdom.json --target cpp --output animal_kingdom.hpp
```

Or use the Python API:

```python
from concept_hierarchy import ch_compile

code = ch_compile("animal_kingdom.json", target="cpp")
print(code)
```

## External files

- Root level `"external": [...]`: packages, i.e. root files with a `name` (by file, or by name when found in the package
  search paths). An object `{"file": <package>, "exclude": {"concepts": [...], "instances": [...]}}` or
  `{"file": <package>, "import": [...]}` (root file only) leaves out names that the hierarchy defines itself, or keeps
  only the listed names and what their definitions mention.
- `"concepts": {..., "external:": [...]}` and `"instances": {..., "external:": [...]}`: files that are plain objects of
  concept / instance definitions. `"concepts"` and `"instances"` may also be the path of such a file.
- A relative path is looked up next to the file naming it, then in the package's root directory (`metadata.rootDirectory`).

## Function arguments and values

- An argument is `"<Type>"` or `["<Type>", <accessor>, <provenance>]`, accessor and provenance optional and in either order:
  `Get` (default), `Modify`, `GetModify`; `Any` (default), `Addr`, `ResetAddr`, `NoAddr`.
  A result (`res`) takes `Get`/`Modify` (default) and `NoAddr` (default)/`Addr`.
- `"outputConfidence"` (Functions): `"product"` (default) or `"implementation"`, or an object per output.
- `"associateWithStandardSerialization"` (ValueDomains): `"timestamp"`, `"duration"` or `"number"`.
- `{"unknown:": "<Type>"}`: a value of that type that is not known, for `ResetAddr` arguments and to declare a global
  that another file defines.
- `{"conf:": {"value": 2, "confidence": 0.5, "lastMeasured": "31.12.2026 18:00:00"}}`: a copy of a literal, variable or Function evaluation with the given confidence and/or time (at least one of the two), for
  property values and property defaults (static or not) and, without `lastMeasured`, for global variables and
  Function arguments.

The full rules are in [SEMANTIC_RULES.md](documentation/SEMANTIC_RULES.md).

## Instances

`"a": {"Instance<Dog>": {"instanceName": "b", ...}}` defines the instance `b` (a global variable of its own, a new
name); `a` is another name of it, like `"a": "b"`. Without `instanceName`, or with `"a"`, the instance is named like
the variable.

## Supported backends

| Target | Flag           | Output               |
|--------|----------------|----------------------|
| C++    | `--target cpp` | Header file (`.hpp`) |

## Contributing

Please read the [contribution guide](CONTRIBUTING.md) for full details on DCO
sign-off, GPG commit signing, coding standards, and the PR checklist.

**Quickstart:**

```bash
git clone https://github.com/AndreiCostinescu/ConceptHierarchy.git
cd ConceptHierarchy
python dev.py setup python
```

`python dev.py setup python` installs dev dependencies (including ruff and
pre-commit) and registers the git hooks so formatting and linting run
automatically on every commit.

```bash
python dev.py lint python      # check formatting + linting
python dev.py format python    # auto-fix formatting and safe lint issues
pytest                         # run the test suite
```

## License

This project is licensed under the [Apache License 2.0](LICENSE).