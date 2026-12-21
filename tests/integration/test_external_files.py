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
        (directory / f"{file_name}.json").write_text(json.dumps({"concepts": {}, "instances": instances}))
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
    (tmp_path / "globals.json").write_text(json.dumps({"instances": {"g": 1}}))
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
    (tmp_path / "sub" / "outer.json").write_text(json.dumps({"concepts": {}, "external": ["inner.json"]}))
    (tmp_path / "sub" / "inner.json").write_text(json.dumps({"instances": {"g": 1}}))
    root = {**build_hierarchy({}), "external": ["sub/outer.json"]}
    (tmp_path / "root.json").write_text(json.dumps(root))

    checker = ConceptHierarchyChecker(ConceptHierarchyDefinition.create_by_parser(str(tmp_path / "root.json")))
    checker.check()

    assert set(checker.context.model.instances) == {"g"}


def test_a_nested_external_path_falls_back_to_the_root_directory(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "outer.json").write_text(json.dumps({"concepts": {}, "external": ["shared.json"]}))
    (tmp_path / "shared.json").write_text(json.dumps({"instances": {"g": 1}}))
    root = {**build_hierarchy({}), "external": ["sub/outer.json"]}
    (tmp_path / "root.json").write_text(json.dumps(root))

    checker = ConceptHierarchyChecker(ConceptHierarchyDefinition.create_by_parser(str(tmp_path / "root.json")))
    checker.check()

    assert set(checker.context.model.instances) == {"g"}


def test_the_file_next_to_the_including_file_wins_over_the_root_directory(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "outer.json").write_text(json.dumps({"concepts": {}, "external": ["shared.json"]}))
    (tmp_path / "sub" / "shared.json").write_text(json.dumps({"instances": {"local": 1}}))
    (tmp_path / "shared.json").write_text(json.dumps({"instances": {"root": 1}}))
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
    root["concepts"]["external"] = ["sub/concepts.json"]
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
    root["concepts"]["external"] = ["concepts.json"]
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
