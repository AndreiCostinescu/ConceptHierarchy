# Copyright 2026 ConceptHierarchy Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Root keys, `external` files and definition order."""

from __future__ import annotations

import json

import pytest

from concept_hierarchy.definitions.concept_hierarchy import ConceptHierarchyDefinition
from concept_hierarchy.errors import CHSemanticError, CHSyntaxError
from concept_hierarchy.validator.checker import ConceptHierarchyChecker
from tests.ch_support import build_hierarchy, check_concepts, check_hierarchy


def check_files(directory, root_instances: dict, **external_instances: dict):
    """Check a root file with `root_instances` that includes one external file per keyword argument."""
    for file_name, instances in external_instances.items():
        (directory / f"{file_name}.json").write_text(
            json.dumps({"name": f"Package{file_name}", "concepts": {}, "instances": instances})
        )
    root = build_hierarchy({}, instances=root_instances)
    root["external"] = [f"{file_name}.json" for file_name in external_instances]
    root_file = directory / "root.json"
    root_file.write_text(json.dumps(root))

    checker = ConceptHierarchyChecker(ConceptHierarchyDefinition.create_by_parser(str(root_file)))
    checker.check()
    return checker


def test_distinct_globals_of_all_files_are_merged(tmp_path):
    checker = check_files(tmp_path, {"a": 1}, first={"b": 2}, second={"c": 3})

    assert set(checker.context.model.instances) == {"a", "b", "c"}


def test_a_global_of_the_root_file_can_not_be_defined_again_in_an_external_file(tmp_path):
    with pytest.raises(CHSemanticError, match="duplicate instance"):
        check_files(tmp_path, {"g": 1}, first={"g": 2})


def test_a_global_can_not_be_defined_in_two_external_files(tmp_path):
    with pytest.raises(CHSemanticError, match="duplicate instance"):
        check_files(tmp_path, {}, first={"g": 1}, second={"g": 2})


def test_an_external_global_named_like_a_concept_is_reported_as_such(tmp_path):
    with pytest.raises(CHSemanticError, match="also a concept name"):
        check_files(tmp_path, {}, first={"Integer": 1})


def test_an_external_file_may_hold_instances_only(tmp_path):
    (tmp_path / "globals.json").write_text(json.dumps({"name": "Globals", "instances": {"g": 1}}))
    root = build_hierarchy({})
    root["external"] = ["globals.json"]
    (tmp_path / "root.json").write_text(json.dumps(root))

    checker = ConceptHierarchyChecker(ConceptHierarchyDefinition.create_by_parser(str(tmp_path / "root.json")))
    checker.check()

    assert set(checker.context.model.instances) == {"g"}


@pytest.mark.parametrize("key", ["$schema", "description"])
def test_descriptive_root_keys_are_allowed(key):
    check_hierarchy({**build_hierarchy({}), key: "text"})


def test_an_unknown_root_key_is_named():
    with pytest.raises(CHSyntaxError, match="extra keys \\['author'\\]"):
        check_hierarchy({**build_hierarchy({}), "author": "me"})


def test_nested_external_paths_are_relative_to_the_including_file(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "outer.json").write_text(
        json.dumps({"name": "Outer", "concepts": {}, "external": ["inner.json"]})
    )
    (tmp_path / "sub" / "inner.json").write_text(json.dumps({"name": "Inner", "instances": {"g": 1}}))
    root = {**build_hierarchy({}), "external": ["sub/outer.json"]}
    (tmp_path / "root.json").write_text(json.dumps(root))

    checker = ConceptHierarchyChecker(ConceptHierarchyDefinition.create_by_parser(str(tmp_path / "root.json")))
    checker.check()

    assert set(checker.context.model.instances) == {"g"}


def test_a_nested_external_path_falls_back_to_the_root_directory_of_its_package(tmp_path):
    (tmp_path / "sub").mkdir()
    outer = {"name": "Outer", "metadata": {"rootDirectory": ".."}, "concepts": {}, "external": ["shared.json"]}
    (tmp_path / "sub" / "outer.json").write_text(json.dumps(outer))
    (tmp_path / "shared.json").write_text(json.dumps({"name": "Shared", "instances": {"g": 1}}))
    root = {**build_hierarchy({}), "external": ["sub/outer.json"]}
    (tmp_path / "root.json").write_text(json.dumps(root))

    checker = ConceptHierarchyChecker(ConceptHierarchyDefinition.create_by_parser(str(tmp_path / "root.json")))
    checker.check()

    assert set(checker.context.model.instances) == {"g"}


def test_the_file_next_to_the_including_file_wins_over_the_root_directory(tmp_path):
    (tmp_path / "sub").mkdir()
    outer = {"name": "Outer", "metadata": {"rootDirectory": ".."}, "concepts": {}, "external": ["shared.json"]}
    (tmp_path / "sub" / "outer.json").write_text(json.dumps(outer))
    (tmp_path / "sub" / "shared.json").write_text(json.dumps({"name": "Local", "instances": {"local": 1}}))
    (tmp_path / "shared.json").write_text(json.dumps({"name": "Shared", "instances": {"root": 1}}))
    root = {**build_hierarchy({}), "external": ["sub/outer.json"]}
    (tmp_path / "root.json").write_text(json.dumps(root))

    checker = ConceptHierarchyChecker(ConceptHierarchyDefinition.create_by_parser(str(tmp_path / "root.json")))
    checker.check()

    assert set(checker.context.model.instances) == {"local"}


def test_a_data_file_is_looked_up_next_to_the_defining_file_before_the_root_directory(tmp_path):
    (tmp_path / "sub").mkdir()
    concept = {"Thing": {"directParents": ["Concept"], "data": "thing_data.json"}}
    (tmp_path / "sub" / "concepts.json").write_text(json.dumps(concept))
    (tmp_path / "sub" / "thing_data.json").write_text(json.dumps({"properties": {"local": "Integer"}}))
    (tmp_path / "thing_data.json").write_text(json.dumps({"properties": {"root": "Integer"}}))
    root = build_hierarchy({})
    root["concepts"]["external:"] = ["sub/concepts.json"]
    (tmp_path / "root.json").write_text(json.dumps(root))

    checker = ConceptHierarchyChecker(ConceptHierarchyDefinition.create_by_parser(str(tmp_path / "root.json")))
    checker.check()

    assert set(checker.context.model.domain_concepts["Thing"].property_types) == {"local"}


def test_a_chain_of_data_files_is_resolved_relative_to_the_file_just_read(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "deeper").mkdir()
    concept = {"Thing": {"directParents": ["Concept"], "data": "sub/first.json"}}
    (tmp_path / "concepts.json").write_text(json.dumps(concept))
    (tmp_path / "sub" / "first.json").write_text(json.dumps("deeper/second.json"))
    (tmp_path / "sub" / "deeper" / "second.json").write_text(json.dumps("third.json"))
    (tmp_path / "sub" / "deeper" / "third.json").write_text(json.dumps({"properties": {"chained": "Integer"}}))
    root = build_hierarchy({})
    root["concepts"]["external:"] = ["concepts.json"]
    (tmp_path / "root.json").write_text(json.dumps(root))

    checker = ConceptHierarchyChecker(ConceptHierarchyDefinition.create_by_parser(str(tmp_path / "root.json")))
    checker.check()

    assert set(checker.context.model.domain_concepts["Thing"].property_types) == {"chained"}


@pytest.mark.parametrize("child_first", [True, False])
def test_a_child_may_be_defined_before_its_parent(child_first):
    parent = {"directParents": ["ValueDomain"], "abstract": True, "data": {"templateContext": ["T"]}}
    child = {
        "directParents": ["Base"],
        "data": {"templateContext": {"order": ["U"], "U": "ValueDomain", "substitution": {"Base:T": "U"}}},
    }
    concepts = [("Child", child), ("Base", parent)]
    check_concepts(dict(concepts if child_first else reversed(concepts)))


# -- the three kinds of inclusion ------------------------------------------------------------------------------------


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content))


def check_root(directory, root: dict, **options):
    write(directory / "root.json", root)
    parse_options = {key: value for key, value in options.items()}
    checker = ConceptHierarchyChecker(
        ConceptHierarchyDefinition.create_by_parser(str(directory / "root.json"), parse_options)
    )
    checker.check()
    return checker


def test_instance_files_are_listed_in_the_external_of_the_instances(tmp_path):
    write(tmp_path / "globals.json", {"g": 1, "external:": ["more.json"]})
    write(tmp_path / "more.json", {"h": 2})
    root = build_hierarchy({}, instances={"a": 0, "external:": ["globals.json"]})

    checker = check_root(tmp_path, root)

    assert set(checker.context.model.instances) == {"a", "g", "h"}


def test_a_global_named_external_is_an_ordinary_global(tmp_path):
    checker = check_root(tmp_path, build_hierarchy({}, instances={"external": 1}))

    assert set(checker.context.model.instances) == {"external"}


def test_concept_files_are_listed_in_the_external_of_the_concepts(tmp_path):
    write(
        tmp_path / "things.json",
        {"Thing": {"directParents": ["Concept"], "data": {"properties": {}}}, "external:": ["more.json"]},
    )
    write(tmp_path / "more.json", {"Other": {"directParents": ["Concept"], "data": {"properties": {}}}})
    root = build_hierarchy({})
    root["concepts"]["external:"] = ["things.json"]

    checker = check_root(tmp_path, root)

    assert {"Thing", "Other"} <= set(checker.context.model.concepts)


def test_the_old_external_of_the_concepts_names_the_new_key(tmp_path):
    root = build_hierarchy({})
    root["concepts"]["external"] = ["things.json"]

    with pytest.raises(CHSyntaxError, match='"external:"'):
        check_root(tmp_path, root)


def test_a_package_is_not_accepted_in_the_external_of_the_concepts(tmp_path):
    write(tmp_path / "package.json", {"name": "Package", "concepts": {}})
    root = build_hierarchy({})
    root["concepts"]["external:"] = ["package.json"]

    with pytest.raises(CHSyntaxError, match="is a Concept Hierarchy definition"):
        check_root(tmp_path, root)


def test_a_plain_concepts_file_is_not_a_package(tmp_path):
    write(tmp_path / "things.json", {"Thing": {"directParents": ["Concept"]}})
    root = {**build_hierarchy({}), "external": ["things.json"]}

    with pytest.raises(CHSyntaxError, match="is not a package"):
        check_root(tmp_path, root)


def test_a_package_needs_a_name(tmp_path):
    write(tmp_path / "package.json", {"concepts": {}, "instances": {"g": 1}})
    root = {**build_hierarchy({}), "external": ["package.json"]}

    with pytest.raises(CHSyntaxError, match='needs a "name"'):
        check_root(tmp_path, root)


@pytest.mark.parametrize("section", ["concepts", "instances"])
def test_a_section_may_be_the_path_of_a_file(tmp_path, section):
    root = build_hierarchy({}, instances={})
    if section == "concepts":
        write(
            tmp_path / "section.json",
            {**root["concepts"], "Thing": {"directParents": ["Concept"], "data": {"properties": {}}}},
        )
        root["concepts"] = "section.json"
    else:
        write(tmp_path / "section.json", {"g": 1})
        root["instances"] = "section.json"

    checker = check_root(tmp_path, root)

    assert (
        "Thing" in checker.context.model.concepts if section == "concepts" else "g" in checker.context.model.instances
    )


def test_a_section_file_may_not_be_a_package(tmp_path):
    write(tmp_path / "package.json", {"name": "Package", "concepts": {}})
    root = {**build_hierarchy({}), "concepts": "package.json"}

    with pytest.raises(CHSyntaxError, match="is a Concept Hierarchy definition"):
        check_root(tmp_path, root)


def test_a_package_is_imported_once_whichever_way_it_is_reached(tmp_path):
    write(tmp_path / "base.json", {"name": "Base", "instances": {"b": 1}})
    write(tmp_path / "left.json", {"name": "Left", "external": ["base.json"], "instances": {"l": 1}})
    write(tmp_path / "right.json", {"name": "Right", "external": ["base.json"], "instances": {"r": 1}})
    root = {**build_hierarchy({}), "external": ["left.json", "right.json"]}

    checker = check_root(tmp_path, root)

    assert set(checker.context.model.instances) == {"b", "l", "r"}


def test_packages_that_import_each_other_are_rejected(tmp_path):
    write(tmp_path / "a.json", {"name": "A", "external": ["b.json"]})
    write(tmp_path / "b.json", {"name": "B", "external": ["a.json"]})
    root = {**build_hierarchy({}), "external": ["a.json"]}

    with pytest.raises(CHSemanticError, match="import each other"):
        check_root(tmp_path, root)


def test_two_packages_with_the_same_name_are_rejected(tmp_path):
    write(tmp_path / "a.json", {"name": "Same", "instances": {"a": 1}})
    write(tmp_path / "b.json", {"name": "Same", "instances": {"b": 1}})
    root = {**build_hierarchy({}), "external": ["a.json", "b.json"]}

    with pytest.raises(CHSemanticError, match="Two packages are named"):
        check_root(tmp_path, root)


def test_a_package_is_found_by_its_name_in_a_search_path(tmp_path):
    write(tmp_path / "packages" / "tools" / "tools.json", {"name": "Tools", "instances": {"t": 1}})
    root = {**build_hierarchy({}), "external": ["Tools"]}

    checker = check_root(tmp_path, root, package_search_paths=[str(tmp_path / "packages")])

    assert set(checker.context.model.instances) == {"t"}


def test_an_unknown_package_name_is_reported(tmp_path):
    root = {**build_hierarchy({}), "external": ["Missing"]}

    with pytest.raises(CHSyntaxError, match="was not found in the package search paths"):
        check_root(tmp_path, root)


def test_objects_in_the_external_of_a_package_are_rejected(tmp_path):
    write(tmp_path / "package.json", {"name": "Package", "external": [{"file": "other.json", "import": []}]})
    root = {**build_hierarchy({}), "external": ["package.json"]}

    with pytest.raises(CHSyntaxError, match="only allowed in the root file"):
        check_root(tmp_path, root)


def test_excluded_names_of_a_package_are_defined_by_the_hierarchy_itself(tmp_path):
    write(tmp_path / "package.json", {"name": "Package", "instances": {"keep": 1, "drop": 2}})
    root = build_hierarchy({}, instances={"drop": 3})
    root["external"] = [{"file": "package.json", "exclude": {"instances": ["drop"]}}]

    checker = check_root(tmp_path, root)

    assert set(checker.context.model.instances) == {"keep", "drop"}


def test_excluding_a_name_the_package_does_not_define_is_rejected(tmp_path):
    write(tmp_path / "package.json", {"name": "Package", "instances": {"keep": 1}})
    root = build_hierarchy({})
    root["external"] = [{"file": "package.json", "exclude": {"instances": ["missing"]}}]

    with pytest.raises(CHSemanticError, match="does not define it"):
        check_root(tmp_path, root)


def test_a_selective_import_keeps_the_closure_of_the_names_it_needs(tmp_path):
    package = {
        "name": "Package",
        "instances": {"wanted": "needed", "needed": 1, "unrelated": 2},
    }
    write(tmp_path / "package.json", package)
    root = build_hierarchy({})
    root["external"] = [{"file": "package.json", "import": ["wanted"]}]

    checker = check_root(tmp_path, root)

    assert checker.ch.is_variable("wanted") and checker.ch.is_variable("needed")
    assert not checker.ch.is_variable("unrelated")
    assert checker.ch.filtered_packages == {"Package": (0, 3)}


def test_a_selective_import_of_a_name_the_package_does_not_define_is_rejected(tmp_path):
    write(tmp_path / "package.json", {"name": "Package", "instances": {"a": 1}})
    root = build_hierarchy({})
    root["external"] = [{"file": "package.json", "import": ["b"]}]

    with pytest.raises(CHSemanticError, match="does not define it"):
        check_root(tmp_path, root)


def test_a_package_that_a_whole_package_imports_is_whole(tmp_path):
    write(tmp_path / "base.json", {"name": "Base", "instances": {"b": 1, "c": 2}})
    write(tmp_path / "whole.json", {"name": "Whole", "external": ["base.json"], "instances": {"w": 1}})
    root = build_hierarchy({})
    root["external"] = ["whole.json", {"file": "base.json", "import": ["b"]}]

    checker = check_root(tmp_path, root)

    assert set(checker.context.model.instances) == {"b", "c", "w"}


def test_the_root_directory_of_the_hierarchy_is_set_by_its_metadata(tmp_path):
    write(tmp_path / "shared" / "globals.json", {"g": 1})
    root = build_hierarchy({}, instances={"external:": ["globals.json"]})
    root["metadata"] = {"rootDirectory": "shared"}

    checker = check_root(tmp_path, root)

    assert set(checker.context.model.instances) == {"g"}
