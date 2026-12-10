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

"""``associateWithStandardSerialization`` and ``outputConfidence``."""

from __future__ import annotations

import pytest

from concept_hierarchy.errors import ConceptHierarchyError
from tests.integration.test_expression_parsing import build_hierarchy, check_hierarchy, error_messages


def value_domain(association: str | None = None, instantiation: object = "string", **data) -> dict:
    data["instantiation"] = {"type": "string", "pattern": "^s:"} if instantiation == "string" else instantiation
    if association is not None:
        data["associateWithStandardSerialization"] = association
    return {"directParents": ["ValueDomain"], "data": data}


def function(interface: dict, **data) -> dict:
    return {"directParents": ["Function"], "data": {"interface": interface, **data}}


def check(concepts: dict | None = None, instances: dict | None = None):
    return check_hierarchy(build_hierarchy(concepts or {}, instances=instances))


def rejected(concepts: dict | None = None, instances: dict | None = None) -> str:
    with pytest.raises(ConceptHierarchyError) as error:
        check(concepts, instances)
    return error_messages(error.value)


class TestAssociateWithStandardSerialization:
    @pytest.mark.parametrize("serialization", ["timestamp", "duration", "number"])
    def test_a_value_domain_can_be_associated(self, serialization):
        context = check({"Moment": value_domain(serialization)})
        assert context.model.ch.standard_serializations == {serialization: "Moment"}

    def test_only_the_known_serializations(self):
        assert "must be one of" in rejected({"Moment": value_domain("date")})

    def test_one_value_domain_per_serialization(self):
        concepts = {"A": value_domain("timestamp"), "B": value_domain("timestamp")}
        assert "both associated" in rejected(concepts)

    def test_not_for_templates(self):
        concepts = {"Moment": value_domain("timestamp", templateContext=["T"])}
        assert "can not define" in rejected(concepts)

    def test_not_for_functions(self):
        concepts = {"F": function({}, associateWithStandardSerialization="number")}
        assert "extra keys" in rejected(concepts)


class TestOutputConfidence:
    INTERFACE = {
        "a": "Integer",
        "b": ["Integer", "Modify"],
        "c": ["Integer", "ResetAddr"],
        "res": "Integer",
    }

    def schemes(self, **data) -> dict:
        return dict(check({"F": function(self.INTERFACE, **data)}).model.functions["F"].output_confidence)

    def test_the_default_is_product(self):
        assert self.schemes() == {"res": "product", "b": "product", "c": "product"}

    def test_one_scheme_for_all_outputs(self):
        assert set(self.schemes(outputConfidence="implementation").values()) == {"implementation"}

    def test_a_scheme_per_output(self):
        assert self.schemes(outputConfidence={"b": "implementation"})["b"] == "implementation"
        assert self.schemes(outputConfidence={"b": "implementation"})["res"] == "product"

    def test_it_is_inherited(self):
        concepts = {
            "Base": {**function(self.INTERFACE, outputConfidence="implementation"), "abstract": True},
            "Sub": {"directParents": ["Base"], "data": {"interface": {}}},
        }
        assert set(check(concepts).model.functions["Sub"].output_confidence.values()) == {"implementation"}

    @pytest.mark.parametrize("definition", ["sum", {"res": "sum"}])
    def test_unknown_schemes(self, definition):
        assert "must be one of" in rejected({"F": function(self.INTERFACE, outputConfidence=definition)})

    def test_an_input_is_not_an_output(self):
        concepts = {"F": function(self.INTERFACE, outputConfidence={"a": "product"})}
        assert "not among its outputs" in rejected(concepts)

    def test_not_for_value_domains(self):
        assert "extra keys" in rejected({"Moment": value_domain(outputConfidence="product")})
