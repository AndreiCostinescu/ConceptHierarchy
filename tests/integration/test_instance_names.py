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

"""
An instance that has another name than the global variable that defines it.

``"a": {"Instance<Dog>": {"instanceName": "b", ...}}`` defines the instance ``b``, as a global variable of its
own, and ``a`` is another name (an alias) of it -- like ``"a": "b"`` is one of a variable ``b``. The two names
are one variable: ``b`` is the entry of ``ch.instances``, and ``a`` resolves to it.

``b`` must be a new name. It is an error if an entry of ``instances`` defines ``b`` already (also one that comes
later), if another variable defines an instance named ``b``, if ``b`` is a concept name, or if it is not a valid
name. The instance name is the literal ``"s:b"`` or the plain name ``"b"``; with the name of the variable it is
no alias.
"""

from __future__ import annotations

import pytest

from tests.integration.test_variable_scopes import accepted, rejection


def dog(instance_name: str | None, **properties) -> dict:
    content: dict = {"concepts": ["s:Dog"], "properties": {"age": 2, "breed": "s:lab", **properties}}
    if instance_name is not None:
        content["instanceName"] = instance_name
    return {"Instance<Dog>": content}


class TestAliasOfAnInstance:
    @pytest.mark.parametrize("instance_name", ["s:rex", "rex"])
    def test_the_instance_is_a_variable_of_its_own_and_the_variable_is_another_name_of_it(self, instance_name):
        context = accepted({"a": dog(instance_name)})
        ch = context.ch
        assert "rex" in ch.instances
        assert "a" not in ch.instances
        assert ch.variable_aliases["a"] == "rex"
        assert ch.is_variable("a") and ch.is_variable("rex")
        assert ch.canonical_variable_name("a") == "rex"
        assert str(context.model.instances["rex"].value_type) == "Instance<[Dog], []>"
        assert "a" not in context.model.instances

    def test_a_reference_to_the_variable_is_a_name_of_the_instance(self):
        ch = accepted({"a": dog("s:rex"), "reference": "a"}).ch
        assert ch.variable_aliases["reference"] == "rex"

    def test_the_errors_of_the_instance_point_at_the_entry_of_the_variable(self):
        ch = accepted({"a": dog("s:rex")}).ch
        definition, location = ch.get_variable_definition("a")
        assert definition.name == "rex"
        assert definition.definition_location()[-1] == "a"
        assert location[-1] == "ref:a"

    def test_the_order_of_the_data_is_kept(self):
        names = list(accepted({"a": dog("s:rex"), "c": dog("s:fido")}).ch.instances)
        assert names.index("rex") < names.index("fido")
        assert names[-2:] == ["rex", "fido"]

    @pytest.mark.parametrize("instance_name", ["s:a", "a", None])
    def test_the_name_of_the_variable_is_no_alias(self, instance_name):
        ch = accepted({"a": dog(instance_name)}).ch
        assert "a" in ch.instances
        assert "a" not in ch.variable_aliases


class TestNameOfTheInstance:
    def test_a_variable_with_that_name_is_an_error(self):
        error = rejection({"a": dog("s:one")})
        assert "already a global variable" in str(error)

    def test_a_variable_with_that_name_defined_later_is_an_error(self):
        error = rejection({"a": dog("s:laterVariable"), "laterVariable": {"Integer": 1.0}})
        assert "already a global variable" in str(error)

    def test_an_alias_with_that_name_is_an_error(self):
        error = rejection({"a": dog("s:one"), "oneRef": "one"})
        assert "already a global variable" in str(error)
        error = rejection({"a": dog("s:oneRef")})
        assert "already a global variable" in str(error)

    def test_the_instance_of_another_variable_with_that_name_is_an_error(self):
        error = rejection({"a": dog("s:rex"), "c": dog("s:rex")})
        assert "already a global variable" in str(error)

    def test_a_concept_name_is_an_error(self):
        error = rejection({"a": dog("s:Dog")})
        assert "also a concept name" in str(error)

    def test_an_invalid_name_is_an_error(self):
        error = rejection({"a": dog("s:no valid-name")})
        assert "valid" in str(error)
