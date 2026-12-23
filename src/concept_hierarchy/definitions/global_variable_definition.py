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

from concept_hierarchy.definitions.definition import DefinitionInsideConceptHierarchy, LocationOfCheckData
from concept_hierarchy.definitions.utils import check_ch_name
from concept_hierarchy.errors import CHSyntaxError, LocationId, PathPart


def instance_name_of_definition(definition_data: object) -> str | None:
    """
    The name that the instance gives itself in the data of a global variable that defines an instance, i.e. the
    ``b`` of ``{"<Type>": {"instanceName": "b", ...}}`` (a literal ``"s:b"`` as well), else ``None``.

    This reads the syntax only: whether ``<Type>`` is an instance Type is for the caller to decide.
    """
    if not isinstance(definition_data, dict) or len(definition_data) != 1:
        return None
    (content,) = definition_data.values()
    instance_name = content.get("instanceName") if isinstance(content, dict) else None
    if not isinstance(instance_name, str):
        return None
    return instance_name[2:] if instance_name.startswith("s:") else instance_name


class GlobalVariableDefinition(DefinitionInsideConceptHierarchy):
    global_variable_name: str = "Global Variable"

    def __init__(
        self,
        name: str,
        definition_data: object,
        definition_location_id: LocationId,
        defined_by: str | None = None,
    ):
        """
        :param defined_by: the global variable whose entry in the data defines this one, if that has another name:
            an instance that has another name than the variable defining it is a variable of its own
            (``name``), and the variable defining it is another name (an alias) of it.
            The locations of this definition are those of that entry.
        """
        self.defining_variable_name = name if defined_by is None else defined_by
        self.orig_data = None
        self.value = None
        self.value_type = None
        self.deserialize_with_value = False
        self.is_literal = False
        self.is_instance = False
        super().__init__(name, definition_data, definition_location_id)

    def check(self):
        super()._check_impl(check_type_of_data=False)
        if not check_ch_name(self.name, allow_starting_with_underscore=True):
            raise CHSyntaxError(
                f"Names of global variables must be valid non-digit-starting string names, not {self.name}",
                location_id=self.location_id(),
                part=PathPart.KEY,
            )

    def definition_type(self) -> str:
        return GlobalVariableDefinition.global_variable_name

    def definition_location(self) -> LocationId:
        return super().definition_location() + [self.defining_variable_name]

    def location_of_impl(self, *keywords: str) -> LocationOfCheckData:
        # processes name-of-variable keyword (after processing parent keywords: "concepts"/"instances")
        # if there will be subclasses of this; extend this code with logic on when to raise StopLocationOfCheck
        return self.check_location_id(
            super().location_of_impl(*keywords),
            GlobalVariableDefinition.definition_location(self),
            location_check=self.name,
            previous_location=self.definition_location_id[-1],
            allow_start_at_this_location=True,
        )

    def check_syntax(self):
        if not self.is_reference():
            self.value = self.definition_data

    def check_semantics(self):
        """
        self.value_type, self.is_literal = determine_value_type(self.value, GlobalValueDomainInstance.template_context)
        self.deserialize_with_value = False
        self.is_instance = self.value_type.is_subtype_of("InstanceBase")
        if self.is_literal:
            pass
        elif self.is_instance:
            # temporary fix until values are correctly processed in python as well
            #  (1: creation/literal; 2: sub-type-creation; 3) function-call)
            self.deserialize_with_value = True
        else:
            # collect the used types in the definition to pass to valueDomains/generationUtils.cpp
            self.value = Expression.process_expression(
                self.value_type,
                ExpressionProvenance.ANY,
                ExpressionAccess.GET,
                self.value,
                GlobalValueDomainInstance.template_context,
                GlobalValueDomainInstance.global_variable_context,
            )
        """
        pass
