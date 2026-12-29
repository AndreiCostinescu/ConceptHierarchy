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

"""``associateWithStandardSerialization``, ``outputConfidence``, ``unknown:`` and ``conf:``."""

from __future__ import annotations

import json

import pytest

from concept_hierarchy.data.expressions.subexpressions import ConfidenceExpression, UnknownValueExpression
from concept_hierarchy.definitions.concept_hierarchy import ConceptHierarchyDefinition
from concept_hierarchy.errors import ConceptHierarchyError
from concept_hierarchy.validator.checker import ConceptHierarchyChecker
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


UNKNOWN = {"unknown:": "Integer"}


def caller(argument: object, provenance: str = "ResetAddr") -> dict:
    return {
        "F": function({"out": ["Integer", "Modify", provenance], "res": "Integer"}),
        "G": function({"x": "Integer", "res": "Integer", "_defaultArgumentValues": {"x": {"F": {"out": argument}}}}),
    }


class TestUnknownValue:
    def test_at_a_reset_addr_argument_and_as_its_default(self):
        concepts = caller(UNKNOWN)
        concepts["F"]["data"]["interface"]["_defaultArgumentValues"] = {"out": UNKNOWN}
        check(concepts)

    @pytest.mark.parametrize("provenance", ["Any", "Addr"])
    def test_not_at_other_arguments(self, provenance):
        assert "unknown value is only allowed" in rejected(caller(UNKNOWN, provenance))

    @pytest.mark.parametrize("value", [{"unknown:": "String"}, {"unknown:": "Nothing"}, {"unknown:": 1}])
    def test_invalid_types(self, value):
        assert "unknown value" in rejected(caller(value))
        assert "Provenance violation" not in rejected(caller(value))

    def test_a_declared_global(self):
        context = check(instances={"g": UNKNOWN})
        assert isinstance(context.model.instances["g"].value.value, UnknownValueExpression)


class TestDeclaredGlobalsAcrossFiles:
    def check_files(self, tmp_path, root_instances: dict, *external_instances: dict):
        for index, instances in enumerate(external_instances):
            (tmp_path / f"{index}.json").write_text(
                json.dumps({"name": f"Package{index}", "concepts": {}, "instances": instances})
            )
        root = build_hierarchy({}, instances=root_instances)
        root["external"] = [f"{index}.json" for index in range(len(external_instances))]
        (tmp_path / "root.json").write_text(json.dumps(root))
        checker = ConceptHierarchyChecker(ConceptHierarchyDefinition.create_by_parser(str(tmp_path / "root.json")))
        checker.check()
        return checker.context.model.instances

    @pytest.mark.parametrize("declared_first", [True, False])
    def test_the_definition_replaces_the_declaration(self, tmp_path, declared_first):
        files = [{"g": UNKNOWN}, {"g": 1}]
        instances = self.check_files(tmp_path, {}, *(files if declared_first else reversed(files)))
        assert not instances["g"].value.value.is_unknown_value

    def test_two_declarations(self, tmp_path):
        with pytest.raises(ConceptHierarchyError, match="declared twice"):
            self.check_files(tmp_path, {"g": 1}, {"g": UNKNOWN}, {"g": UNKNOWN})

    def test_the_definition_must_be_of_the_declared_type(self, tmp_path):
        with pytest.raises(ConceptHierarchyError, match="is declared as"):
            self.check_files(tmp_path, {"g": "s:text"}, {"g": UNKNOWN})


def conf(value: object = 1, **content) -> dict:
    return {"conf:": {"value": value, **content}}


ASSOCIATED = {
    "Moment": value_domain("timestamp"),
    "Certainty": value_domain("number", {"type": "string", "pattern": "^s:"}),
}


class TestConfidenceOfGlobals:
    @pytest.mark.parametrize("value", [conf(confidence=0.5), conf({"Integer": 2}, confidence=0)])
    def test_accepted(self, value):
        context = check(instances={"g": value})
        assert isinstance(context.model.instances["g"].value.value, ConfidenceExpression)
        assert context.model.instances["g"].value_type.full_name == "Integer"

    def test_the_confidence_may_be_an_expression_of_the_associated_value_domain(self):
        check(ASSOCIATED, {"g": conf(confidence={"Certainty": "s:high"})})

    @pytest.mark.parametrize("value", [{"F": {}}, {"fEval:F": {}}])
    def test_the_confidence_of_a_function_evaluation_is_mandatory(self, value):
        concepts = {"F": function({"res": "Integer"})}
        assert "give" in rejected(concepts, {"g": conf(value)})

    @pytest.mark.parametrize("value", [{"F": {}}, {"fEval:F": {}}])
    def test_the_value_may_be_a_function_evaluation(self, value):
        check({"F": function({"res": "Integer"})}, {"g": conf(value, confidence=0.5)})

    def test_last_measured_replaces_a_missing_confidence_of_an_evaluation(self):
        concepts = {
            "F": function({"res": "Integer"}),
            "Pet": {
                "directParents": ["Concept"],
                "data": {
                    "properties": {
                        "age": {
                            "valueDomain": "Integer",
                            "default": conf({"F": {}}, lastMeasured="31.12.2026 18:00:00"),
                        }
                    }
                },
            },
        }
        check(concepts)

    def test_the_confidence_of_a_variable_is_mandatory(self):
        assert "give" in rejected(instances={"other": "s:x", "g": conf("other")})

    def test_the_value_may_be_a_variable(self):
        check(instances={"other": "s:x", "g": conf("other", confidence=0.5)})

    def test_the_value_is_not_unknown(self):
        assert "unknown value" in rejected(instances={"g": conf({"unknown:": "Integer"})})

    def test_the_value_may_be_a_function_instantiation(self):
        context = check({"F": function({"res": "Integer"})}, {"g": conf({"fInst:F": {}}, confidence=0.5)})
        assert context.model.instances["g"].value_type.full_name == "F"

    @pytest.mark.parametrize(
        ("value", "message"),
        [
            (conf(confidence=2), "not in [0, 1]"),
            (conf(confidence="s:high"), "no ValueDomain is associated"),
            (conf(lastMeasured="s:31.12.2026 18:00:00"), "expected an object"),
            ({"conf:": {"confidence": 1}}, "Could not determine the type"),
        ],
    )
    def test_rejected(self, value, message):
        assert message in rejected(instances={"other": 1, "g": value})


class TestConfidenceExpressionWithoutConfidenceOrLastMeasured:
    @pytest.mark.parametrize("value", [1, {"F": {}}])
    def test_is_its_value_and_rejected(self, value):
        concepts = {"F": function({"res": "Integer"})}
        assert "give" in rejected(concepts, {"other": 1, "g": conf(value)})

    def test_the_message_names_what_the_place_allows(self):
        assert 'give "confidence". Otherwise, the expression is the value itself' in rejected(instances={"g": conf(1)})
        age = {"valueDomain": "Integer", "default": conf(1)}
        concepts = {"Pet": {"directParents": ["Concept"], "data": {"properties": {"age": age}}}}
        assert 'give "confidence" or "lastMeasured". Otherwise, the expression is the value itself' in rejected(
            concepts
        )


class TestConfidenceOfArguments:
    @pytest.mark.parametrize("provenance", ["Any", "NoAddr"])
    def test_at_an_argument_and_as_its_default(self, provenance):
        interface = {"x": ["Integer", "Get", provenance], "res": "Integer"}
        concepts = {
            "F": function({**interface, "_defaultArgumentValues": {"x": conf(confidence=0.5)}}),
            "G": function(
                {"y": "Integer", "res": "Integer", "_defaultArgumentValues": {"y": {"F": {"x": conf(confidence=0.5)}}}}
            ),
        }
        check(concepts)

    @pytest.mark.parametrize("provenance", ["Addr", "ResetAddr"])
    def test_not_at_addressable_places(self, provenance):
        assert "Provenance violation" in rejected(caller(conf(confidence=0.5), provenance))

    def test_the_confidence_of_an_evaluation_is_mandatory(self):
        concepts = caller(conf({"F": {"out": 1}}), "Any")
        assert "give" in rejected(concepts)

    def test_an_evaluation_with_a_confidence(self):
        check(caller(conf({"F": {"out": 1}}, confidence=0.5), "Any"))

    def test_no_last_measured(self):
        value = conf(lastMeasured="31.12.2026 18:00:00")
        assert "expected an object" in rejected(caller(value, "Any"))

    def test_not_in_a_member_of_a_literal(self):
        schema = {"type": "object", "additionalProperties": False, "properties": {"v": {"type": "Integer"}}}
        concepts = {"Box": value_domain(instantiation=schema)}
        check(concepts, {"b": {"Box": {"v": 1}}})
        assert "only allowed for Function arguments" in rejected(concepts, {"b": {"Box": {"v": conf(confidence=0.5)}}})


class TestConfidenceOfProperties:
    CONCEPTS = {
        "Pet": {"directParents": ["Concept"], "data": {"properties": {"age": {"valueDomain": "Integer"}}}},
        "Data": value_domain(
            instantiation={"type": "object", "additionalProperties": False, "properties": [["props(Pet)", "x"]]}
        ),
    }

    def data(self, age: object) -> dict:
        return {"n": 1, "d": {"Data": {"age": age}}}

    @pytest.mark.parametrize(
        "value",
        [
            conf(2, confidence=0.5),
            conf(2, lastMeasured="31.12.2026 18:00:00"),
            conf(2, lastMeasured="s:2026-12-31-18-00-00:000000001"),
            conf("n", confidence=0.5),
        ],
    )
    def test_accepted(self, value):
        check(self.CONCEPTS, self.data(value))

    def test_as_the_default_of_a_static_property(self):
        age = {"valueDomain": "Integer", "static": True, "default": conf(2, lastMeasured="31.12.2026 18:00:00")}
        check({"Pet": {"directParents": ["Concept"], "data": {"properties": {"age": age}}}})

    def test_last_measured_may_be_an_expression_of_the_associated_value_domain(self):
        check({**self.CONCEPTS, **ASSOCIATED}, self.data(conf(2, lastMeasured={"Moment": "s:now"})))

    @staticmethod
    def static_default(default: object) -> dict:
        age = {"valueDomain": "Integer", "static": True, "default": default}
        return {
            "F": function({"res": "Integer"}),
            "Pet": {"directParents": ["Concept"], "data": {"properties": {"age": age}}},
        }

    @pytest.mark.parametrize("static", [None, False, True])
    @pytest.mark.parametrize(
        "default", [conf(2, confidence=0.5), conf(2, lastMeasured="31.12.2026 18:00:00"), conf("n", confidence=0.5)]
    )
    def test_as_the_default_of_a_property(self, static, default):
        age = {"valueDomain": "Integer", "default": default}
        if static is not None:
            age["static"] = static
        check({"Pet": {"directParents": ["Concept"], "data": {"properties": {"age": age}}}}, {"n": 1})

    @pytest.mark.parametrize("static", [None, False])
    @pytest.mark.parametrize("value", [{"unknown:": "Integer"}, conf(1)])
    def test_not_an_unknown_value_or_nesting_in_the_default_of_a_non_static_property(self, static, value):
        age = {"valueDomain": "Integer", "default": conf(value)}
        if static is not None:
            age["static"] = static
        assert "conf:" in rejected({"Pet": {"directParents": ["Concept"], "data": {"properties": {"age": age}}}})

    def test_a_variable_as_the_default_of_a_static_property(self):
        check(self.static_default(conf("n", confidence=0.5)), {"n": 1})
        assert "give" in rejected(self.static_default(conf("n")), {"n": 1})

    @pytest.mark.parametrize("value", [{"F": {}}, {"fEval:F": {}}])
    def test_an_evaluation_in_the_default_of_a_static_property(self, value):
        assert "give" in rejected(self.static_default(conf(value)), {"n": 1})
        check(self.static_default(conf(value, confidence=0.5)), {"n": 1})

    @pytest.mark.parametrize("value", [{"unknown:": "Integer"}, conf(1)])
    def test_not_unknown_or_nesting_in_the_default_of_a_static_property(self, value):
        assert "conf:" in rejected(self.static_default(conf(value)), {"n": 1})

    @pytest.mark.parametrize(
        ("value", "message"),
        [
            (conf(2, lastMeasured="s:yesterday"), "no ValueDomain is associated"),
            (conf(2, confidence=-1), "not in [0, 1]"),
            (conf("s:two"), "conf:"),
            (conf({"unknown:": "Integer"}), "unknown value"),
        ],
    )
    def test_rejected(self, value, message):
        assert message in rejected(self.CONCEPTS, self.data(value))
