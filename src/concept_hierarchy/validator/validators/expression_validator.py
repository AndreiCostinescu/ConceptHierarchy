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
import warnings
from contextlib import contextmanager
from typing import Iterator

from frozendict import frozendict

from concept_hierarchy.data.contexts.context import ConceptHierarchyContext
from concept_hierarchy.data.contexts.template_context import TemplateContext
from concept_hierarchy.data.contexts.variable_context import VariableContext, VariableStackFrame
from concept_hierarchy.data.expressions.expression import Expression
from concept_hierarchy.data.expressions.expression_utils import (
    FunctionArgumentAccessor,
    FunctionArgumentProvenance,
    FunctionInterpretation,
    FunctionResultAccessor,
    ValueDomainArgumentProvenance,
)
from concept_hierarchy.data.expressions.instantiated_value import ParsedValue
from concept_hierarchy.data.jsonschema import CHSchemaNode
from concept_hierarchy.data.parsers.expression_parser import (
    ExpressionParserValidator,
    GroundedArgumentDefault,
    expansion_cycle_expression,
    parse_expression,
)
from concept_hierarchy.data.parsers.value_instantiation_parser import parse_value
from concept_hierarchy.data.type_template_variables.constraint_formula import ConstraintGroup
from concept_hierarchy.data.types.concept_hierarchy_types import (
    ConceptHierarchyTemplateArgument,
    InstantiatedType,
    InstantiatedVariadicGroup,
    TemplateDependentType,
    TypeValue,
)
from concept_hierarchy.data.utils import MISSING
from concept_hierarchy.data.validators.template_argument_constraints_validator import TypeTemplateInstantiationValidator
from concept_hierarchy.data.validators.type_validator import parse_convert_type, parse_convert_type_in_template_context
from concept_hierarchy.definitions.concept_definition_functions import FunctionDefinition
from concept_hierarchy.errors import CHSemanticError, CHWarning, ConceptHierarchyError, LocationId, PathPart


class ExpressionValidator(ExpressionParserValidator):
    def __init__(self, context: ConceptHierarchyContext):
        self.context = context
        self.instantiated_types: dict[str, InstantiatedType] = {}
        """Ground types, memoized by their text -- which is their whole meaning, wherever they are written."""

        self.parsed_types: dict[tuple[str, tuple[str, ...], tuple[str, ...], str | None, str], TypeValue] = {}
        """
        Types memoized by their text **and the context that gives that text its meaning**.

        Keyed by the text alone, this was wrong: `parse_convert_type_in_template_context` reads the ambient
        template context, so ``Box<T>`` is ``Box<A:T>`` inside ``A<T>`` and ``Box<B:T>`` inside ``B<T>``,
        and the second concept was handed the first one's parse. Where the two variables even had different
        *names* the leak was caught -- by a bare ``assert`` in `substitute`, so an author's mistake came out
        as an `AssertionError` naming a concept they had not mentioned.

        The identifier is part of the key as well as the context, because that is what a template variable
        is tagged with: two concepts can declare identically-shaped contexts and still mean different variables by them.
        """
        self.resolved_instantiation_schemas: dict[tuple[str, int], CHSchemaNode] = {}
        """(application full name, constraint group index) -> schema substituted for that application."""

        self._default_sites: dict[int, tuple[CHSchemaNode, TemplateContext, dict | None, int]] = {}
        """Registered default sites, by node identity: how to parse each one when it is first needed."""

        self._grounded_function_defaults: dict[tuple[str, str], GroundedArgumentDefault] = {}
        """
        Every Function argument default already grounded, keyed ``(application full_name, argument)``.

        Both the memo and the on-path guard: an entry is written *before* its default is parsed, marked
        `GroundedArgumentDefault.in_progress`, so a default that reaches itself finds it there. Keyed by
        application rather than by the declaring Function so that two call sites evaluating the same
        application share the work, and two different applications of it do not.
        """

        self._declared_defaults_parsed_early: dict[tuple[str, str], Expression] = {}
        """
        Declared Function argument defaults already parsed *as the declaration would parse them*, keyed
        ``(declaring Function, argument)`` -- see `put_parsed_function_argument_default`. Populated only by
        grounding, and only while `init_expressions` has not come to the declaring Function yet, which is
        the one window in which grounding meets a default the declaration has not parsed.
        """

        self._resolving: set[int] = set()
        """The default sites on the current resolution path. Re-entering one is an expansion cycle."""

    def is_concept(self, candidate_concept_name: str) -> bool:
        return self.context.ch.is_concept(candidate_concept_name)

    def is_template_variable(self, candidate_template_variable_name: str) -> bool:
        return self.context.template_context.has_template_variable(candidate_template_variable_name)

    def is_literal_template_variable(self, candidate_literal_template_variable_name: str) -> bool:
        return self.context.template_context.is_literal_template_variable(candidate_literal_template_variable_name)

    def get_literal_template_var_constraint(self, literal_template_variable_name: str) -> str:
        return self.context.template_context.constraint_sort(literal_template_variable_name)

    def is_variable(self, candidate_variable_name: str) -> bool:
        return self.context.variable_context.has_variable(
            self.context.ch.canonical_variable_name(candidate_variable_name)
        )

    def get_variable_type(self, variable_name: str) -> TypeValue:
        # A global variable may be written under any of its names; the variable context is keyed by the
        # canonical one. Local names can not collide with an alias -- a Function argument, a property or a
        # concept function sharing a global variable's name is rejected in `check_after_parsing_concepts`.
        return self.context.variable_context.get(self.context.ch.canonical_variable_name(variable_name))

    def get_variable_scope_index(self, variable_name: str) -> int:
        return self.context.variable_context.frame_index_of(self.context.ch.canonical_variable_name(variable_name))

    def is_read_only_variable(self, variable_name: str) -> bool:
        if self.get_variable_scope_index(variable_name) != 0:
            return False  # (a Function argument or a variable of a nested call shadows the global variable)
        global_variable = self.context.model.instances.get(self.context.ch.canonical_variable_name(variable_name))
        return global_variable is not None and global_variable.is_read_only

    def is_type_abstract(self, candidate_type: InstantiatedType | TemplateDependentType) -> bool:
        return not self.context.model.value_domains[candidate_type.clean_name].instantiable

    def is_a_subtype_of_b(self, a: InstantiatedType, b: InstantiatedType, location_id: LocationId) -> bool:
        return self.context.type_application_constraints_validator.is_a_subtype_of_b(a, b, location_id)

    def create_instantiated_type(self, instantiated_type_name: str, location_id: LocationId) -> InstantiatedType:
        if instantiated_type_name not in self.instantiated_types:
            self.instantiated_types[instantiated_type_name] = parse_convert_type(
                instantiated_type_name, self.context.type_validator, location_id
            )
            self.parsed_types[self._parsed_type_key(instantiated_type_name)] = self.instantiated_types[
                instantiated_type_name
            ]
        return self.instantiated_types[instantiated_type_name]

    def _parsed_type_key(self, type_name: str) -> tuple[str, tuple[str, ...], tuple[str, ...], str | None, str]:
        """
        What makes two occurrences of the same type text the same type -- see :attr:`parsed_types`.

        The three components after the text are everything `parse_convert_type_in_template_context` reads
        beyond the text itself. *(audited)* it reaches the validator only through:

        * `is_template_variable` and `get_available_template_variables` -> the context's **variables**;
        * `is_variadic_template_variable` -> also its **variadic variables**;
        * the instantiation-constraint validation of every nested type -> its **constraint**;
        * `get_identifier_where_types_are_defined` -> the **identifier** a template variable is tagged with.

        Everything else it consults -- `is_concept`, `canonical_concept_name`, `resolved_type_alias`,
        `get_template_data_of`, `full_type_name` -- reads `context.ch`, which is fixed for the whole check
        and so cannot distinguish two occurrences.

        Built from the components rather than from ``str(template_context)``, although both would work!
        """
        template_context = self.context.template_context
        return (
            type_name,
            tuple(template_context.variables),
            tuple(sorted(template_context.variadic_variables)),
            None if template_context.empty else repr(template_context.constraint),
            self.context.template_context.name_of_type_defining_the_template_variables,
        )

    def create_possibly_template_dependent_type(self, type_name: str, location_id: LocationId) -> TypeValue:
        key = self._parsed_type_key(type_name)
        if key not in self.parsed_types:
            self.parsed_types[key] = parse_convert_type_in_template_context(
                type_name, self.context.type_validator, location_id
            )
            if isinstance(self.parsed_types[key], InstantiatedType):
                # A ground result means the text names no template variable, so its meaning does not
                # depend on where it was written. Thus, the memo only by the name of the type is safe to store.
                self.instantiated_types[type_name] = self.parsed_types[key]
        return self.parsed_types[key]

    def get_substituted_value_domain_instantiation_schema(
        self, type_name: InstantiatedType | TemplateDependentType
    ) -> TypeValue:
        raise NotImplementedError

    def get_substituted_function_interface(
        self, ch_type: InstantiatedType
    ) -> tuple[tuple[str, ...], set[str], InstantiatedType | None, ValueDomainArgumentProvenance | None]:
        raise NotImplementedError

    def get_properties_of_concepts(self, concepts: list[str]) -> dict[str, InstantiatedType]:
        raise NotImplementedError

    def get_type_of_instance_property_or_function(
        self, instance_name: str, instance_type: InstantiatedType, prop_or_func_name: str, location_id: LocationId
    ) -> InstantiatedType:
        if not self.is_a_subtype_of_b(
            instance_type, self.create_instantiated_type("InstanceBase", location_id), location_id
        ):
            raise CHSemanticError(
                f"Expected the type of the instance {instance_name} to be a subtype of InstanceBase, but isn't!",
                location_id=location_id,
                part=PathPart.VALUE,
            )
        if (
            prop_or_func_name not in self.context.ch.all_domain_concept_properties
            and prop_or_func_name not in self.context.ch.all_domain_concept_functions
        ):
            raise CHSemanticError(
                f"Interpreted {prop_or_func_name} as the name of a property or function of {instance_name}, but it is "
                f"not registered in this Concept Hierarchy!",
                location_id=location_id,
                part=PathPart.VALUE,
            )
        concept_defining_prop_of_func = self.context.ch.all_domain_concept_properties.get(prop_or_func_name, None)
        if concept_defining_prop_of_func is None:
            concept_defining_prop_of_func = self.context.ch.all_domain_concept_functions[prop_or_func_name]
        not_certain_that_has_property = True
        if instance_type.full_name != "InstanceBase":
            # compute substitution of Instance's AcceptConcepts template variable
            subst_res = self.context.type_application_constraints_validator.create_substitution_for(
                "Instance", instance_type, location_id, self.get_current_template_context()
            )[0]
            assert subst_res[0] == "AcceptConcepts"
            variadic_group = subst_res[1]
            assert isinstance(variadic_group, InstantiatedVariadicGroup)
            accept_concepts = variadic_group.variadic_group
            # reject concepts don't need to be checked.
            for accept_concept in accept_concepts:
                if self.context.ch.is_a_subconcept_of_b(
                    accept_concept.full_name, concept_defining_prop_of_func, include_self=True
                ):
                    not_certain_that_has_property = False
                    break
        if instance_type.full_name == "InstanceBase" or not_certain_that_has_property:
            warnings.warn(
                CHWarning(
                    f"Instance {instance_name} of type {instance_type} may not have {prop_or_func_name} as a property "
                    f"or function!",
                    location_id=location_id,
                )
            )
        if prop_or_func_name in self.context.model.domain_concepts[concept_defining_prop_of_func].property_types:
            return self.context.model.domain_concepts[concept_defining_prop_of_func].property_types[prop_or_func_name]
        assert prop_or_func_name in self.context.model.domain_concepts[concept_defining_prop_of_func].function_types
        return self.context.model.domain_concepts[concept_defining_prop_of_func].function_types[prop_or_func_name]

    def get_if_has_instantiation_schema(
        self, type_data: TypeValue
    ) -> tuple[tuple[ConstraintGroup, CHSchemaNode], ...] | None:
        """
        If the type is fully instantiated, return the schema.
        If the type is a TemplateDependentType, return all instantiation schemas.
        Otherwise, return None

        :param type_data: the type to check for an instantiation schema
        :return:
        """
        if not isinstance(type_data, (InstantiatedType, TemplateDependentType)):
            return None

        assert self.is_concept(type_data.clean_name)
        concept_name = type_data.clean_name
        assert concept_name in self.context.model.value_domains
        value_domain_instantiation = self.context.model.value_domains[concept_name].instantiation
        return value_domain_instantiation

    def validate_value_against_schema(
        self,
        schema: CHSchemaNode,
        value: object,
        location_id: LocationId,
        template_substitution: dict[str, ConceptHierarchyTemplateArgument] | None,
        expansion_depth: int,
        function_interpretation: FunctionInterpretation,
    ) -> tuple[ParsedValue, list[ConceptHierarchyError]]:
        return parse_value(
            value,
            schema,
            self.context.instantiation_values_validator,
            location_id,
            template_substitution,
            expansion_depth,
            function_interpretation,
        )

    def register_default_site(
        self,
        node: CHSchemaNode,
        template_context: TemplateContext,
        template_substitution: dict | None,
        expansion_depth: int,
    ) -> None:
        # Keyed by identity, which needs two things to be safe, both of which hold:
        #
        # - the id can not be recycled after this in the traversal.
        #   Enforced, because this registry stores the node itself and so keeps it alive for as long as the entry exists
        # - the node can not be *copied* after being registered, which would leave the copy unregistered.
        #   `CHSchemaNode` is NOW only ever copied by `substitute_schema` and `_copy_schema`, both called from
        #   `build_resolved_instantiation_schema` -- which registers afterward, on the tree it returns,
        #   and is itself guarded by the resolved-schema cache. Registration is therefore the last thing
        #   that happens to a node. **If another copy is ever introduced between the two, this breaks
        #   silently**: the copy's default is simply never resolved.
        #
        # Identity is also the only correct key: `CHSchemaNode` is an `eq=True` dataclass and hence
        # unhashable, and two distinct sites can compare equal anyway (which would be wrong).
        self._default_sites[id(node)] = (node, template_context, template_substitution, expansion_depth)

    def resolve_default_site(self, node: CHSchemaNode) -> Expression | None:
        if node.parsed_default_expr is not None:
            return node.parsed_default_expr
        site = self._default_sites.get(id(node))
        if site is None:
            # Not a site of a schema resolved for a ground application; nothing to resolve here.
            return None
        _node, template_context, template_substitution, expansion_depth = site
        if id(node) in self._resolving:
            # Reached while it is still being resolved: the expansion needs this very default in order to produce it.
            # Memoized, because a site that is cyclic once is cyclic always.
            node.parsed_default_expr = expansion_cycle_expression(node)
            return node.parsed_default_expr
        self._resolving.add(id(node))
        try:
            # The depth counted is how many *applications* deep this is, recorded when the schema was
            # built -- deliberately not the length of the current resolution path. See
            # `register_default_site`: a long path within one schema is finite by construction and must
            # not be bounded, while a path that keeps generating new applications is not and must be.
            # Counts application builds, not the length of this path -- see `register_default_site`: a
            # long path within the schemas already built is finite by construction and must not be
            # bounded, while one that keeps generating applications is not and must be.
            #
            # The **declaring concept's** context, because a `default` may name that concept's own
            # template variables -- ``{"Box<T>": ...}`` at a site of ``W<T>``. `template_substitution`
            # grounds them afterwards, but the text has to parse first, and `T` has to be in scope for it
            # to. The empty context appeared to work only because `create_possibly_template_dependent_type`
            # caches by the type's *text*, so the declaration-time parse had already put `Box<T>` there;
            # with that entry cold the resolve-time parse fails with "'T' is not a template variable".
            with self.template_context_scope(template_context):
                node.parsed_default_expr = parse_expression(
                    node.default_expr,
                    node.custom_type,
                    node.provenance,
                    FunctionArgumentAccessor.GET,
                    self,
                    node.location_id + ["default"],
                    template_substitution=template_substitution,
                    expansion_depth=expansion_depth,
                )
        finally:
            self._resolving.discard(id(node))
        return node.parsed_default_expr

    def get_resolved_instantiation_schema(self, cache_key: tuple[str, int]) -> CHSchemaNode | None:
        return self.resolved_instantiation_schemas.get(cache_key)

    def put_resolved_instantiation_schema(self, cache_key: tuple[str, int], schema: CHSchemaNode) -> None:
        self.resolved_instantiation_schemas[cache_key] = schema

    def get_default_expansion_depth_limit(self) -> int:
        return self.context.ch.get_expansion_depth_limit_for_default_instantiation_expressions()

    def get_default_serialization_concept_name_for(self, json_value_type: str) -> str | None:
        return self.context.ch.default_serializations.get(json_value_type, None)

    def get_function_return_interface(
        self, f_name
    ) -> tuple[TypeValue, FunctionResultAccessor, ValueDomainArgumentProvenance] | None:
        assert f_name in self.context.model.functions
        if not self.context.model.functions[f_name].returns_something:
            return None
        f = self.context.model.functions[f_name]
        return f.evaluation_result_type, f.evaluation_result_access_type, f.evaluation_result_provenance_type

    def is_function_argument(self, f_name, f_arg_name) -> bool:
        assert f_name in self.context.model.functions
        return f_arg_name in self.context.model.functions[f_name].evaluation_argument_types

    def get_function_arguments(self, f_name) -> set[str]:
        assert f_name in self.context.model.functions
        return set(self.context.model.functions[f_name].evaluation_argument_types)

    def get_required_function_arguments(self, f_name) -> set[str]:
        assert f_name in self.context.model.functions
        f = self.context.model.functions[f_name]
        return set(f.evaluation_argument_types) - set(f.evaluation_default_arguments)

    def get_standard_serialization_type(self, serialization: str, location_id: LocationId) -> InstantiatedType | None:
        value_domain = self.context.ch.standard_serializations.get(serialization)
        return None if value_domain is None else self.create_instantiated_type(value_domain, location_id)

    def get_function_argument_interface(
        self, f_name, f_arg_name
    ) -> tuple[TypeValue, FunctionArgumentAccessor, FunctionArgumentProvenance]:
        assert f_name in self.context.model.functions
        f = self.context.model.functions[f_name]
        assert f_arg_name in f.evaluation_argument_types
        return (
            f.evaluation_argument_types[f_arg_name],
            f.evaluation_argument_access_type[f_arg_name],
            f.evaluation_argument_provenance_type[f_arg_name],
        )

    def get_default_argument_dependencies(self, f_name) -> frozendict[str, frozenset[str]] | None:
        assert f_name in self.context.model.functions
        f = self.context.model.functions[f_name]
        if f.is_default_argument_dependencies_initialized():
            return f.default_argument_dependencies
        return None

    def get_function_argument_default_source(self, f_name: str, f_arg_name: str) -> object:
        assert f_name in self.context.model.functions, f_name
        # Breadth-first over the Function and its Function parents, mirroring the merge `init_expressions`
        # performs -- but off the *definitions*, which hold the declared JSON from the start.
        to_visit, seen = [f_name], set()
        while to_visit:
            name = to_visit.pop(0)
            if name in seen:
                continue
            seen.add(name)
            definition = self.context.ch.concepts.get(name)
            if (
                isinstance(definition, FunctionDefinition)
                and f_arg_name in definition.evaluation_argument_default_values
            ):
                return definition.evaluation_argument_default_values[f_arg_name]
            model = self.context.model.functions.get(name)
            if model is not None:
                to_visit.extend(parent for parent in model.direct_parents if parent in self.context.ch.functions)
        return MISSING

    def get_parsed_function_argument_default(self, f_name: str, f_arg_name: str) -> Expression | None:
        assert f_name in self.context.model.functions, f_name
        parsed = self.context.model.functions[f_name].evaluation_argument_default_value_expressions.get(f_arg_name)
        if parsed is not None:
            return parsed
        # The model is filled one Function at a time; before this one's turn, a parse that *is* the
        # declaration's may already exist because grounding produced it.
        return self._declared_defaults_parsed_early.get((f_name, f_arg_name), None)

    def put_parsed_function_argument_default(self, f_name: str, f_arg_name: str, expression: Expression) -> None:
        definition = self.context.ch.concepts.get(f_name)
        assert isinstance(definition, FunctionDefinition)
        if f_arg_name not in definition.evaluation_argument_default_values:
            # `f_name` only *inherits* this default. The declaring Function parses it in its own scope and against
            # its own argument type, and this parse used `f_name`'s scope -- which is the same today, but nothing here
            # guarantees it, so the entry is declined rather than keyed to a Function that did not produce it.
            return
        # There is exactly one writer per key. Every later visit to this default is not reparsed because of this entry!
        assert (f_name, f_arg_name) not in self._declared_defaults_parsed_early, (
            f'the declared default of argument "{f_arg_name}" of {f_name} was parsed a second time'
        )
        self._declared_defaults_parsed_early[(f_name, f_arg_name)] = expression

    @contextmanager
    def template_context_scope(self, template_context: TemplateContext) -> Iterator[None]:
        """
        Run with the ambient template context replaced, and restored however the block is left.

        Every place that begins parsing text from a *different origin* needs this. The parser answers "is
        this name a template variable?" from ambient state, so text carried in from somewhere else is read
        against whatever the checker was walking unless the origin is declared -- see
        ``documentation/TODO_TEMPLATE_CONTEXT_IS_AMBIENT.md``. There are two such origins: grounding a
        Function's declared default (`function_argument_scope`, which swaps the variable scope with it) and
        resolving an instantiation default (`resolve_default_site`).

        A context manager rather than an assignment because `parse_expression` is re-entrant and may leave
        by raising.
        """
        previous = self.context.template_context
        self.context.set_template_context(template_context)
        try:
            yield
        finally:
            self.context.set_template_context(previous)

    @contextmanager
    def function_argument_scope(
        self, arguments: dict[str, TypeValue], template_context: TemplateContext | None, *, append: bool
    ) -> Iterator[None]:
        previous = self.context.variable_context
        assert previous is not None, "there is no variable context to scope"
        if append:
            self.context.variable_context.push_variable_context(VariableStackFrame(arguments))
        else:
            # Frame 0 is the global variables -- `check_expressions_in_concept_hierarchy` starts from an empty
            # context and `init_expressions` pushes them first, before anything Function- or ValueDomain-local.
            # Those stay; every frame above them is dropped for the duration.
            globals_frame = previous.stack_frames[0] if previous.stack_frames else VariableStackFrame()
            self.context.set_variable_context(VariableContext([globals_frame, VariableStackFrame(arguments)]))
        try:
            if template_context is None:
                yield
            else:
                with self.template_context_scope(template_context):
                    yield
        finally:
            if append:
                self.context.variable_context.pop_variable_context()
            else:
                self.context.set_variable_context(previous)

    def get_grounded_function_default(self, application: str, argument: str) -> GroundedArgumentDefault | None:
        return self._grounded_function_defaults.get((application, argument))

    def put_grounded_function_default(self, application: str, argument: str, grounded: GroundedArgumentDefault) -> None:
        self._grounded_function_defaults[(application, argument)] = grounded

    def get_function_variables_to_add_in_existing_scope(self, f_name: str) -> frozendict[str, tuple[TypeValue, bool]]:
        return self.context.model.functions[f_name].new_vars_in_scope

    def add_variables_in_existing_scope(self, vars_to_add: dict[str, tuple[TypeValue, str]]) -> None:
        if vars_to_add:
            self.context.variable_context = self.context.variable_context.add_variables(vars_to_add)

    def get_function_variables_to_add_per_argument(
        self, f_name: str
    ) -> frozendict[str, frozendict[str, tuple[TypeValue, bool]]]:
        return self.context.model.functions[f_name].sub_scope_vars

    def get_current_template_context(self) -> TemplateContext:
        return self.context.template_context

    def get_template_context(self, type_name_clean) -> TemplateContext:
        assert type_name_clean in self.context.model.value_domains
        return self.context.model.value_domains[type_name_clean].template_context

    def get_type_template_instantiation_validator(self) -> TypeTemplateInstantiationValidator:
        return self.context.type_application_constraints_validator
