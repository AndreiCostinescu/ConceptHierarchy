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

"""Parser of Expressions"""

import re
from abc import ABC, abstractmethod
from collections import deque
from contextlib import AbstractContextManager
from copy import copy
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from frozendict import frozendict

from concept_hierarchy.data.contexts.template_context import TemplateContext
from concept_hierarchy.data.expressions.expression import Expression, ExpressionValue
from concept_hierarchy.data.expressions.expression_utils import (
    CONFIDENCE_MARKER,
    UNKNOWN_VALUE_MARKER,
    ConfidencePlace,
    FunctionArgumentAccessor,
    FunctionArgumentProvenance,
    FunctionInterpretation,
    FunctionResultAccessor,
    ValueDomainArgumentProvenance,
    is_marked_expression,
    split_function_interpretation_marker,
)
from concept_hierarchy.data.expressions.instantiated_value import ParsedCustomValue, ParsedValue
from concept_hierarchy.data.expressions.subexpressions import (
    ConfidenceExpression,
    ConstraintGroupAttempt,
    DefaultSerializationExpression,
    ExpressionAttempt,
    ExpressionKind,
    FunctionEvaluation,
    IllFormedExpression,
    InstancePropertyChain,
    InstExpression,
    LiteralTemplateVariableValue,
    NarrowExpression,
    PossibleFunctionEvaluationExpression,
    PossibleInstExpression,
    PossibleNarrowExpression,
    PossibleVariableExpression,
    TemplateDependentExpression,
    UnknownValueExpression,
    Variable,
    VariableWithTemplateType,
    VerifiedTemplateDependentExpression,
)
from concept_hierarchy.data.jsonschema import CHSchemaNode
from concept_hierarchy.data.jsonschema.parsed_schema import LITERAL_KEYWORD_FIELDS, find_reference_cycle
from concept_hierarchy.data.parsers.jsonschema_parser import describe_reference_cycle, resolve_schema_pointer
from concept_hierarchy.data.type_template_variables.constraint_formula import (
    ConstraintGroup,
    HierarchyCheckType,
    NonTypeTemplateConstraintFormula,
    TemplateConstraintOr,
)
from concept_hierarchy.data.type_template_variables.template_substitution import (
    substitute,
    substitute_template_variables_in_value,
)
from concept_hierarchy.data.types.concept_hierarchy_types import (
    TYPE_VALUE_IS_INSTANCE_CHECK,
    ConceptHierarchyTemplateArgument,
    ConceptHierarchyVariadicGroup,
    ExpandedVariadicTemplateVariable,
    InstantiatedType,
    LiteralValue,
    NonVariadicTemplateVariable,
    TemplateDependent,
    TemplateDependentType,
    TemplateVariable,
    TypeValue,
)
from concept_hierarchy.data.utils import MISSING
from concept_hierarchy.data.validators.template_argument_constraints_validator import (
    TemplateContextDeterminator,
    TypeTemplateInstantiationValidator,
    validate_template_argument_value_against_constraint,
    validate_type_against_constraint_formula,
)
from concept_hierarchy.definitions.concept_definition_functions import FunctionDefinition
from concept_hierarchy.definitions.concept_definition_value_domain import ValueDomainDefinition
from concept_hierarchy.definitions.concept_hierarchy import ConceptHierarchyDefinition
from concept_hierarchy.errors import CHSemanticError, ConceptHierarchyError, LocationId, PathPart
from concept_hierarchy.utils import get_items_of_single_entry_dict


@dataclass(frozen=True)
class GroundedArgumentDefault:
    """
    A Function argument's declared default, parsed for **one ground application**.

    Cached on the validator rather than on the declared `Expression`, because the declaration is shared by
    every application and the result is not: `F<Integer>`'s default and `F<String>`'s are different
    expressions from the same text. Keyed by the application, two call sites that evaluate `F<Integer>`
    share this entry, which an expression-local cache could not give them.
    """

    expression: Expression | None
    """``None`` marks an entry that is still being produced -- see `in_progress`."""

    sibling_dependencies: frozenset[str] = frozenset()
    """
    The Function's own arguments this default reads, **as seen once ground**.

    Not the same set as `FunctionData.default_argument_dependencies`, which is collected at definition time
    from a parse with the template variables unbound. That parse stops where the type stops being decidable,
    so a reference nested inside a template-dependent value never becomes a `Variable` and never enters the
    set: with ``arg2: Cell<T>`` defaulting to ``{"b": "arg1"}`` the edge is missing, and with
    ``arg2: Cell<Integer>`` it is there. Grounding is where the rest of the tree finally exists.
    """

    @property
    def in_progress(self) -> bool:
        """Whether this default is on the current grounding path, i.e. grounding it needs itself."""
        return self.expression is None


class ExpressionParserValidator(ABC):
    @abstractmethod
    def is_concept(self, candidate_concept_name: str) -> bool:
        pass

    @abstractmethod
    def is_template_variable(self, candidate_template_variable_name: str) -> bool:
        pass

    @abstractmethod
    def is_literal_template_variable(self, candidate_literal_template_variable_name: str) -> bool:
        pass

    @abstractmethod
    def get_literal_template_var_constraint(self, literal_template_variable_name: str) -> str:
        """Raises an error if the literal template variable name is not valid."""

    @abstractmethod
    def is_variable(self, candidate_variable_name: str) -> bool:
        pass

    @abstractmethod
    def get_variable_type(self, variable_name: str) -> TypeValue:
        pass

    @abstractmethod
    def get_variable_scope_index(self, variable_name: str) -> int:
        """
        The index of the variable stack frame ``variable_name`` resolves in; 0 is the global variables.

        Every `Variable` records it, because the name alone does not say which variable it is: a Function's
        arguments and a nested call's introduce names above the globals and shadow them.
        """

    def is_read_only_variable(self, variable_name: str) -> bool:
        """
        Whether the variable ``variable_name`` (as it resolves now) can not be written: a global variable that is an
        alias of a read-only place, i.e. defined by a Function evaluation with a ``Get`` ``Addr`` result.
        """
        return False

    @abstractmethod
    def is_type_abstract(self, candidate_type: InstantiatedType | TemplateDependentType) -> bool:
        pass

    @abstractmethod
    def is_a_subtype_of_b(self, a: InstantiatedType, b: InstantiatedType, location_id: LocationId) -> bool:
        pass

    @abstractmethod
    def create_instantiated_type(self, instantiated_type_name: str, location_id: LocationId) -> InstantiatedType:
        pass

    @abstractmethod
    def create_possibly_template_dependent_type(self, type_name: str, location_id: LocationId) -> TypeValue:
        pass

    @abstractmethod
    def get_substituted_value_domain_instantiation_schema(
        self, type_name: InstantiatedType | TemplateDependentType
    ) -> TypeValue:
        pass

    @abstractmethod
    def get_substituted_function_interface(
        self, ch_type: InstantiatedType
    ) -> tuple[tuple[str, ...], set[str], InstantiatedType | None, ValueDomainArgumentProvenance | None]:
        pass

    @abstractmethod
    def get_properties_of_concepts(self, concepts: list[str]) -> dict[str, InstantiatedType]:
        pass

    @abstractmethod
    def get_type_of_instance_property_or_function(
        self, instance_name: str, instance_type: InstantiatedType, prop_or_func_name: str, location_id: LocationId
    ) -> InstantiatedType:
        """
        This must raise a CHSemanticError if:
            - instance_type is not a subtype of InstanceBase
            - prop_or_func_name is not a property/function of the type represented by instance_type

        :param instance_name: the name of the instance variable that has the property/function
        :param instance_type: the type which is to-be-checked that it is an instance type that has the property/function
        :param prop_or_func_name: the name of the property/function whose type is to be determined by the function
        :param location_id: the location where this check is being performed
        :return: the InstantiatedType type of the property/function `prop_or_func_name` of `instance_type`
        """

    @abstractmethod
    def get_if_has_instantiation_schema(
        self, type_data: TypeValue
    ) -> tuple[tuple[ConstraintGroup, CHSchemaNode], ...] | None:
        pass

    @abstractmethod
    def validate_value_against_schema(
        self,
        schema: CHSchemaNode,
        value: object,
        location_id: LocationId,
        template_substitution: dict[str, ConceptHierarchyTemplateArgument] | None,
        expansion_depth: int,
        function_interpretation: FunctionInterpretation,
    ) -> tuple[ParsedValue, list[ConceptHierarchyError]]:
        """
        Parse ``value`` against ``schema``, returning the result tree **and** the authoritative error list.

        ``template_context`` is the template context in which this value is to be interpreted/parsed.

        ``template_substitution`` is the *caller's* mapping, not this schema's: ``value`` is text from the
        enclosing expression, so it names the enclosing concept's template variables however many schemas
        deep it is nested. A schema's own defaults are grounded separately, by :func:`resolve_substituted_defaults`.

        Both are needed: the errors are what an :class:`IllFormedExpression` reports when this value turns
        out not to be a valid instantiation, and they cannot be recovered by walking the tree -- trial
        branches and failed ``allOf`` branches deliberately do not attach their errors to retained nodes.
        """

    @abstractmethod
    def get_default_serialization_concept_name_for(self, json_value_type: str) -> str | None:
        pass

    @abstractmethod
    def get_function_return_interface(
        self, f_name
    ) -> tuple[TypeValue, FunctionResultAccessor, ValueDomainArgumentProvenance] | None:
        pass

    @abstractmethod
    def is_function_argument(self, f_name, f_arg_name) -> bool:
        pass

    @abstractmethod
    def get_function_arguments(self, f_name) -> set[str]:
        pass

    @abstractmethod
    def get_required_function_arguments(self, f_name) -> set[str]:
        pass

    @abstractmethod
    def get_standard_serialization_type(self, serialization: str, location_id: LocationId) -> InstantiatedType | None:
        pass

    @abstractmethod
    def get_function_argument_interface(
        self, f_name, f_arg_name
    ) -> tuple[TypeValue, FunctionArgumentAccessor, FunctionArgumentProvenance]:
        pass

    @abstractmethod
    def get_default_argument_dependencies(self, f_name) -> frozendict[str, frozenset[str]] | None:
        pass

    @abstractmethod
    def get_function_argument_default_source(self, f_name: str, f_arg_name: str) -> object:
        """
        The JSON a Function argument's default was written as, or `MISSING` when it has none.

        Read from the **definitions**, including inherited ones, rather than from the parsed model, because
        it has to be answerable before the model has it. Parsing a Function's own default can reach an
        evaluation of that same Function -- `MakeT1`'s default instantiating a `T1` whose schema evaluates
        `MakeT1` again -- and at that moment its parsed defaults are empty by construction. Answering
        "no default" there would drop the one edge that closes such a cycle, at the one moment the
        resolution path still holds it.
        """

    @abstractmethod
    def get_parsed_function_argument_default(self, f_name: str, f_arg_name: str) -> Expression | None:
        """
        The *parsed* form of that default, if it has been parsed yet; ``None`` if it has not.

        ``None`` means "not yet", never "no default" -- `get_function_argument_default_source` answers that.
        Without a parsed form there is nothing to shortcut against, so the call site simply reparses.

        A parse recorded by `put_parsed_function_argument_default` answers this too: it is the declaration's
        own parse, produced early, and there is no sense in which it is less parsed than the one the
        declaring Function's pass will store.
        """

    @abstractmethod
    def put_parsed_function_argument_default(self, f_name: str, f_arg_name: str, expression: Expression) -> None:
        """
        Record ``expression`` as the parse of that declared default, for the declaration itself to reuse.

        Only for an expression that **is** what parsing the declaration produces -- see the conditions at
        the one call site. The declaring Function's own pass then has nothing left to do for that argument,
        which is the point: without this it reparses the same source into an identical tree.

        Whether to keep the entry is the implementation's to decide; a Function that only *inherits* the
        default is not the one whose pass will look for it.
        """

    @abstractmethod
    def function_argument_scope(
        self, arguments: dict[str, TypeValue], template_context: TemplateContext | None, *, append: bool
    ) -> AbstractContextManager[None]:
        """
        Run in the Function's scope: its arguments as the variables, and its own template context.

        Both, because both change together. The text being parsed inside this scope was written *in the
        Function* -- it names the Function's arguments and the Function's template variables -- and the
        parser answers "is this name a variable?" and "is this name a template variable?" from ambient
        state. Swapping one and not the other leaves the second question answered by whichever concept the
        checker happens to be walking: measured, a default naming ``T`` was accepted inside a concept whose
        own variable was called ``T``, and rejected when that unrelated variable was renamed.

        The variable scope is **replaced**, not extended.

        A default may name a sibling, so the Function's arguments have to be in
        scope -- but everything *between* the global frame and them must be out of it, because the parser
        classifies a bare string as a variable before it considers anything else. Leaving an enclosing
        Function's arguments visible lets one of its names capture a string that is meant to be a value:
        `Inner`'s default ``"leak"`` stops being a (mistyped) `String` and silently becomes `Outer`'s
        `leak` argument.
        """

    @abstractmethod
    def get_grounded_function_default(self, application: str, argument: str) -> GroundedArgumentDefault | None:
        """
        The cached grounding of one argument's default for one application, if there is one.

        An entry whose `GroundedArgumentDefault.in_progress` is set means this default is on the current
        grounding path -- a default that evaluates its own Function and leaves the same argument unsupplied
        again -- which is the on-path check that instantiation defaults use, keyed by the ground
        application for the reason node identity is (D2): `F<Integer>` may terminate where `F<Box<Integer>>`
        does not.
        """

    @abstractmethod
    def put_grounded_function_default(self, application: str, argument: str, grounded: GroundedArgumentDefault) -> None:
        """
        Record a grounding, or (with `GroundedArgumentDefault.in_progress`) that one has begun.
        Overwrites existing content.
        """

    @abstractmethod
    def get_function_variables_to_add_in_existing_scope(self, f_name: str) -> frozendict[str, tuple[TypeValue, bool]]:
        pass

    @abstractmethod
    def add_variables_in_existing_scope(self, vars_to_add: dict[str, tuple[TypeValue, str]]) -> None:
        pass

    @abstractmethod
    def get_function_variables_to_add_per_argument(
        self, f_name: str
    ) -> frozendict[str, frozendict[str, tuple[TypeValue, bool]]]:
        pass

    @abstractmethod
    def get_current_template_context(self) -> TemplateContext:
        """
        The template context the text being parsed right now was **written in**.

        Ambient rather than a parameter, because it is ambient either way: the queries that decide what a
        bare name means -- :meth:`is_template_variable`, :meth:`is_literal_template_variable` -- answer from
        it and cannot be handed one. Carrying a second copy alongside only made it possible for the two to
        disagree, which they did wherever a parse began somewhere the ambient had not been set. Every such
        origin now declares itself; see ``documentation/TODO_TEMPLATE_CONTEXT_IS_AMBIENT.md``.

        Distinct from :meth:`get_template_context`, which answers "*that concept's* declared context" and is
        what substitution mappings are built against.
        """

    @abstractmethod
    def get_template_context(self, type_name_clean) -> TemplateContext:
        pass

    @abstractmethod
    def get_type_template_instantiation_validator(self) -> TypeTemplateInstantiationValidator:
        pass

    @abstractmethod
    def register_default_site(
        self,
        node: CHSchemaNode,
        template_context: TemplateContext,
        template_substitution: dict[str, ConceptHierarchyTemplateArgument] | None,
        expansion_depth: int,
    ) -> None:
        """
        Record how ``node``'s default is to be parsed, without parsing it: the substitution of the
        application whose schema ``node`` belongs to, and how many *applications* deep that schema is.

        The depth deliberately counts application builds rather than the length of the resolution path,
        because only one of those can run away. Resolution visits each site at most once -- it is memoized
        as soon as it is parsed, and re-entering one still on the path is reported as a cycle -- so a chain
        *within* the schemas already built is bounded by the number of their default sites, and is finite
        however long it gets. What is not bounded is a path that keeps *generating* applications, each
        with a schema and default sites of its own, and that is what the depth limit exists to stop.
        """

    @abstractmethod
    def resolve_default_site(self, node: CHSchemaNode) -> Expression | None:
        """
        ``node``'s default expression, parsing it now if it has not been parsed yet.

        Returns ``None`` for a node that was never registered, which is any node of a *declared* schema
        rather than of one resolved for a ground application.

        A node reached while it is **already being resolved** is a genuine expansion cycle, and gets an
        `IllFormedExpression` saying so. That is the whole cycle check: being *unresolved* is not being
        cyclic, and the two are only distinguishable by whether the node is on the current resolution path.
        """

    @abstractmethod
    def get_resolved_instantiation_schema(self, cache_key: tuple[str, int]) -> CHSchemaNode | None:
        """
        The instantiation schema already substituted and resolved for one ground application, if it has
        been built. ``cache_key`` is ``(application.full_name, constraint group index)``.

        There is only **one** cache here, not two. The per-application `parsed_default_expr` lives on the
        nodes of the cached copy, so memoizing the schema memoizes the resolved defaults with it.
        """

    @abstractmethod
    def put_resolved_instantiation_schema(self, cache_key: tuple[str, int], schema: CHSchemaNode) -> None:
        """
        Record a resolved schema, **before** its defaults are resolved.

        Publishing it early is deliberate: resolving a default re-enters the parser, and a default that
        comes back round to this same application has to find this entry rather than build a second one.
        """

    @abstractmethod
    def get_default_expansion_depth_limit(self) -> int:
        """
        How many nested *default* expansions are allowed before the parse is rejected.

        Materialising one instantiation default can force materialising another, and that can grow without
        repeating -- a cycle is not the only way for it to fail to terminate -- so the recursion needs a
        bound that is not cycle detection. See ``TODO_DEFAULT_EXPANSION_CYCLES.md`` §9a.
        """


def build_template_substitution(
    template_context_of_concept: TemplateContext, expr_type: TypeValue
) -> dict[str, ConceptHierarchyTemplateArgument]:
    """The concept's template variables bound to the arguments of one of its ground applications."""
    return {
        t_arg_name: t_arg_value
        for t_arg_name, t_arg_value in zip(template_context_of_concept.variables, expr_type.template_arguments)
    }


def _substitute_literal_keywords(
    node: CHSchemaNode, template_substitution: dict[str, ConceptHierarchyTemplateArgument]
) -> CHSchemaNode:
    """
    Put a keyword that was written as a literal template variable back into the schema, now that its value is known.

    ``node`` must already be a copy -- the caller hands one over -- so the declaration is never written to.

    A keyword the mapping does not cover is left as it is: a partial substitution has not decided it yet,
    and the field is what records that it is still waiting. Only the value being *known* moves it into
    `shallow_canonical`, which is what `parse_value` hands to the Draft-07 validator.
    """
    for field_name, (keyword, _applies_to) in LITERAL_KEYWORD_FIELDS.items():
        declared = getattr(node, field_name)
        if declared is None:
            continue
        substituted = template_substitution.get(declared)
        if not isinstance(substituted, LiteralValue):
            continue
        value = substituted.convert_to_value()
        setattr(node, field_name, None)
        node.extra_keywords[keyword] = value
        # Only a custom-type node or a boolean schema gets a non-dict `shallow_canonical`, and neither can
        # carry one of these keywords -- `jsonschema_parser` returns before the keyword loop for both.
        assert isinstance(node.shallow_canonical, dict), f"{node.location_id} has no keyword dict to write to"
        node.shallow_canonical[keyword] = value
    return node


def substitute_schema(
    instantiation_schema: CHSchemaNode,
    template_context_of_concept: TemplateContext,
    expr_type: TypeValue,
    constraint_validator: TypeTemplateInstantiationValidator,
    location_id: LocationId,
) -> CHSchemaNode:
    """
    The instantiation schema of ``expr_type``'s concept, with ``expr_type``'s template arguments
    substituted into the type of every custom-type node **and** into every keyword that was written as a
    literal template variable (``{"minItems": "N"}``).

    Types and literal keywords only. Grounding the ``default`` *expressions* of the result is
    :func:`resolve_substituted_defaults`, which is a separate step because it re-enters the expression
    parser -- it must be driven from `_check_instantiation_schema`, where it can be bounded and (in
    stage 2) memoized per application, rather than from the middle of a schema walk.

    Returns ``instantiation_schema`` itself when there is nothing to substitute, so callers must not
    mutate the result without checking that a substitution actually happened.
    """
    template_substitution = build_template_substitution(template_context_of_concept, expr_type)
    if not template_substitution:
        return instantiation_schema

    replacements: dict[int, CHSchemaNode] = {}
    # Which nodes `replacements` is allowed to be keyed by. Everything `rewire_resolved_refs` looks up is
    # a `ref_resolved`, and those always point into the *declaration* -- a replica is a shallow copy, so it
    # carries the declaration's pointer over unchanged. Recording a replica under its own `id` would
    # therefore add an entry nothing can ever read, keyed by an address that stops being unique the moment
    # that intermediate copy is collected.
    declared_ids = {id(node) for node in instantiation_schema.walk()}

    def _substitute_selector_types(node: CHSchemaNode) -> CHSchemaNode:
        """Expand every `props(...)`/`funcs(...)` argument list of ``node`` (7.6). ``node`` is a copy."""
        for constraint in node.custom_concept_data_constraints:
            constraint.concept_restriction = _expand_selector_types(
                constraint.concept_restriction, template_substitution
            )
        return node

    def _group_to_expand(node: CHSchemaNode) -> tuple[str, tuple[TypeValue, ...]] | None:
        """
        The group ``node``'s unit expands and the arguments to expand it into, or ``None`` if neither.

        ``None`` means both "no variadic in this unit" and "the group is not ground yet".
        The second is not the same as an empty group and must not be collapsed into one: at a template-dependent site
        the arguments are simply unknown, and turning that into zero elements would reject every value
        (`documentation/TODO_VARIADIC_SCHEMA_EXPANSION.md` 5).
        """
        # 2.3 guarantees one group per unit, checked when the schema was parsed, so the first is the one.
        not_expanded_variadic_template_parameter = next(iter(node.variadic_template_parameters_of_this_unit()), None)
        if not_expanded_variadic_template_parameter is None:
            return None
        arguments = _ground_variadic_arguments(template_substitution.get(not_expanded_variadic_template_parameter))
        return None if arguments is None else (not_expanded_variadic_template_parameter, arguments)

    def _replicate(
        element: CHSchemaNode, variadic_template_parameter_name: str, arguments: tuple[TypeValue, ...]
    ) -> list[CHSchemaNode]:
        """One copy of ``element`` per argument, with every `T...` of its unit bound to that argument."""
        depth = len(element.location_id)
        copies: list[CHSchemaNode] = []
        for index, argument in enumerate(arguments):
            # 4.1: inserted where the declared element sat, so a failure inside a copy still points at
            # the one subtree it was written as. Every descendant is rewritten too -- default sites are
            # registered by location, so copies sharing one would overwrite each other.
            discriminator = f"{variadic_template_parameter_name}...:{index}:{argument.full_name}"

            def rebuild(node: CHSchemaNode, binding: bool) -> CHSchemaNode:
                res = copy(node)
                res.location_id = LocationId(
                    list(element.location_id) + [discriminator] + list(node.location_id)[depth:]
                )
                if binding:
                    if node.expands_variadic and node.custom_type.clean_name == variadic_template_parameter_name:
                        res.custom_type = argument
                        res.expands_variadic = False
                    _bind_selector_group(res, variadic_template_parameter_name, argument)
                # 2.3: an element of a *nested* container roots a unit of its own, so its `T...` -- even of
                # this very group -- is not ours to bind. It expands on its own, once per argument, inside
                # this copy; binding it here would silently turn those N into the one argument of this copy.
                # Its location is still rewritten, or the copies would share a default site.
                return res.apply_expanding(lambda child, is_element: [rebuild(child, binding and not is_element)])

            copies.append(rebuild(element, True))
        return copies

    def _parse_and_substitute(node: CHSchemaNode) -> CHSchemaNode:
        if node.is_boolean_schema:
            return node
        if not node.is_custom_type:
            # `apply_expanding` returns a copy with copied containers, so writing the keywords in is safe.
            return _collapse_empty_containers(
                _substitute_literal_keywords(
                    _substitute_selector_types(node.apply_expanding(_expand_and_substitute)), template_substitution
                )
            )
        assert node.custom_type is not None
        # No literal keywords here: `jsonschema_parser` builds a custom-type node in
        # `_finish_custom_type_node`, which never reaches the keyword loop in `_finish_builtin_node`, so
        # such a node carries no `*_def` field to substitute.
        res = copy(node)
        # substitute
        subst_res = substitute_template_variables_in_value(
            node.custom_type,
            template_substitution,
            template_context_of_concept,
            TemplateContext("global"),
            constraint_validator,
            location_id + node.location_id,
        )
        assert isinstance(subst_res, TYPE_VALUE_IS_INSTANCE_CHECK)

        res.custom_type = subst_res
        assert res.custom_type is not None
        return res

    def _expand_and_substitute(node: CHSchemaNode, is_container_element: bool) -> list[CHSchemaNode]:
        expanding = _group_to_expand(node) if is_container_element else None
        if expanding is None:
            rebuilt = _parse_and_substitute(node)
            if id(node) in declared_ids:
                replacements[id(node)] = rebuilt
            return [rebuilt]
        # The copies are bound first and substituted after, so that a `T...` becomes its argument rather
        # than being handed to the type substitutor, which has no binding for a group.
        return [_parse_and_substitute(replica) for replica in _replicate(node, *expanding)]

    substituted = _parse_and_substitute(instantiation_schema)
    # The root is reached by no walk over the *children*, so `_expand_and_substitute` never sees it -- and
    # `"$ref": "#"` is a supported pointer, whose target is exactly that node.
    replacements[id(instantiation_schema)] = substituted
    rewire_resolved_refs(instantiation_schema, substituted, replacements)
    return substituted


def _collapse_empty_containers(node: CHSchemaNode) -> CHSchemaNode:
    """
    Replace a container the expansion emptied with its keyword's identity. ``node`` is already a copy.

    Which identity is a property of the **keyword**, never of the ValueDomain using it, so nothing here
    consults a type. Only the disjunctions need doing:

    * ``anyOf`` / ``oneOf`` are disjunctions, whose identity is **false**. An empty list is worse than
      wrong here, it is *silent*: `_parse_any_of` is guarded by ``if node.any_of``, so no branches means
      no check at all and the node accepts everything -- the exact opposite of what `Variant<>` means. The
      node as a whole becomes the boolean schema `false`, because its other constraints are conjoined
      with that;
    * ``allOf`` is a conjunction, whose identity is **true**, and an empty ``all_of`` already imposes
      nothing. Correct as it stands;
    * an ``items`` tuple left empty is likewise already right: draft-07 applies ``additionalItems`` from
      the end of the tuple, so an empty one with ``additionalItems: false`` admits no elements at all,
      which is the empty tuple. Rewriting it to ``maxItems: 0`` would have to reach `shallow_canonical`,
      which is built when the schema is *declared* -- and writing the keyword after that changes nothing
      *(measured: it made `Tuple<>` accept `[1]`)*.

    An empty array reaching a draft-07 meta-schema check would still be invalid, but none does: that check
    runs once per declaration (`jsonschema_parser._check_meta_schema`), and a declared empty container is
    refused there. A list that is empty *here* was emptied by an expansion, which is not re-validated.
    """
    if node.is_boolean_schema:
        return node
    # The *canonical* form, never `raw`: `raw` is the value as written, typed `object` -- a bool, a string,
    # a list or a dict -- so a membership test against it is as likely to be a substring test as a key
    # lookup. What is being asked is whether the keyword was declared, and `canonical` is where that is.
    declared = node.canonical if isinstance(node.canonical, dict) else {}
    if (node.any_of == [] and "anyOf" in declared) or (node.one_of == [] and "oneOf" in declared):
        collapsed = copy(node)
        collapsed.canonical = False
        collapsed.safe_canonical = False
        collapsed.shallow_canonical = False
        return collapsed
    return node


def _ground_variadic_arguments(group: ConceptHierarchyTemplateArgument | None) -> tuple[TypeValue, ...] | None:
    """
    The arguments ``group`` expands into, or ``None`` while that is not yet decided.

    ``None`` is returned for all three of "the variable is not bound here", "it is not bound to a group at
    all", and "the group is bound but some argument is still a variable" -- because §5 wants the same
    thing done in each: leave the site as written. An empty tuple is the fourth case and means something
    else entirely, so the caller must test ``is None`` rather than truthiness.
    """
    if not isinstance(group, ConceptHierarchyVariadicGroup):
        return None
    if any(argument.depends_on_templates for argument in group.variadic_group):
        return None
    return tuple(group.variadic_group)


def _bind_selector_group(node: CHSchemaNode, variadic_template_parameter: str, argument: TypeValue) -> None:
    """
    Replace ``variadic_template_parameter``'s ``T...`` with ``argument`` in every selector list ``node`` carries.

    The counterpart of binding a `T...` subschema, and for the same reason: a selector written inside a
    unit that replicates belongs to that unit, so 2.3 zips it -- copy *i* selects argument *i*.
    Splicing the whole group into each copy instead would give N copies of N concepts and lose the distinction the
    author wrote.

    The constraint is copied before it is written to: ``node`` is a shallow copy, so its list of
    constraints is fresh but the constraints in it are still the declaration's.
    """
    for index, constraint in enumerate(node.custom_concept_data_constraints):
        restrictions = constraint.concept_restriction
        if restrictions is None or not any(_is_target_parameter(x, variadic_template_parameter) for x in restrictions):
            continue
        bound = copy(constraint)
        bound.concept_restriction = [
            argument if _is_target_parameter(x, variadic_template_parameter) else x for x in restrictions
        ]
        node.custom_concept_data_constraints[index] = bound


def _is_target_parameter(restriction: TypeValue, target_variadic_template_parameter: str) -> bool:
    return (
        isinstance(restriction, ExpandedVariadicTemplateVariable)
        and restriction.clean_name == target_variadic_template_parameter
    )


def _expand_selector_types(
    types: list[TypeValue] | None, template_substitution: dict[str, ConceptHierarchyTemplateArgument]
) -> list[TypeValue] | None:
    """
    Substitute a `props(...)` / `funcs(...)` argument list: splice each ``T...``, bind each plain variable.

    Simpler than a schema container: the elements are bare types, so each is its own replication unit and
    there is no subtree to copy. Two groups in one list therefore need no rule -- they concatenate, just
    as two elements of an `items` tuple do. A group that is not ground is left as it was written, for the
    reason in section 5 of TODO_VARIADIC_SCHEMA_EXPANSION.md.

    A **non-variadic** variable is substituted here too, and has to be: until it is, the list still holds a
    variable, `collect_data` is handed something that is not an `InstantiatedType`, and the selector
    quietly selects nothing. That fails *closed* and looks exactly like a concept with no properties.

    ``None`` is the unrestricted form -- a bare `props`, with no argument list at all -- and is returned
    unchanged. It is not an empty list: ``None`` selects every domain concept, ``[]`` selects none.
    """
    if types is None:
        return None
    expanded: list[TypeValue] = []
    for declared in types:
        if isinstance(declared, ExpandedVariadicTemplateVariable):
            arguments = _ground_variadic_arguments(template_substitution.get(declared.clean_name))
            if arguments is None:
                expanded.append(declared)
            else:
                expanded.extend(arguments)
        elif isinstance(declared, NonVariadicTemplateVariable):
            bound = template_substitution.get(declared.clean_name)
            is_ground_type = isinstance(bound, TYPE_VALUE_IS_INSTANCE_CHECK) and not bound.depends_on_templates
            expanded.append(bound if is_ground_type else declared)
        else:
            expanded.append(declared)
    return expanded


def rewire_resolved_refs(
    declared: CHSchemaNode, rebuilt: CHSchemaNode, replacements: dict[int, CHSchemaNode] | None = None
) -> None:
    """
    Point every ``$ref`` of ``rebuilt`` at *its* copy of the target, not at the declaration's.

    `CHSchemaNode.apply` rebuilds every child a node holds, but `ref_resolved` is a pointer *across* the
    tree rather than a child, so a shallow copy carries the old address over. The rebuilt tree then has
    `$ref` nodes reaching back into the declaration, and two things go wrong at once, both measured:

    * **substitution does not reach through a `$ref`.** ``W<T>`` whose property is ``{"$ref":
      "#/$defs/inner"}`` with ``inner`` of type ``T`` rejected *every* value of *every* application,
      because the value was checked against the unsubstituted ``W:T``;
    * **a `default` under a `$ref` target is never registered.** `build_resolved_instantiation_schema`
      registers default sites by walking the rebuilt tree, and `iter_children` does not follow
      `ref_resolved` -- so the site that is actually reached at parse time is one this application never
      registered, and its default is never resolved.

    `apply` preserves the shape of the tree exactly -- every child position is mapped one-to-one, and a
    boolean schema is returned as itself -- so walking the two in lockstep pairs each old node with its
    replacement. A target that is not in the mapping is left alone: that is a reference into *another*
    concept's schema, which this pass has no business rewriting.
    """
    if replacements is None:
        replacements = {id(old): new for old, new in zip(declared.walk(), rebuilt.walk())}
    # Read from the *rebuilt* node rather than pairing the two walks positionally. A shallow copy carries
    # the declaration's `ref_resolved` over unchanged, so this reaches the same pointer -- and it keeps
    # working once a transform changes a list's length, which a positional pairing cannot (stage B
    # replicates a container element, so the two walks stop lining up). The mapping is then the caller's
    # to supply, because only the transform knows which copy came from which declared node.
    for new in rebuilt.walk():
        if new.ref_resolved is not None:
            new.ref_resolved = replacements.get(id(new.ref_resolved), new.ref_resolved)


def _copy_schema(node: CHSchemaNode) -> CHSchemaNode:
    """A fresh tree with the same content, so that resolving defaults never writes to the declaration."""
    copied = _copy_schema_nodes(node)
    rewire_resolved_refs(node, copied)
    return copied


def _copy_schema_nodes(node: CHSchemaNode) -> CHSchemaNode:
    if node.is_boolean_schema:
        return node
    return node.apply(_copy_schema_nodes)


def expansion_cycle_expression(node: CHSchemaNode) -> Expression:
    """
    What a default site resolves to when expanding it comes back round to needing itself.

    Reported by `_parse_custom` at the point of *materialisation*, which is exactly right: a value that
    **supplies** the key never reads it and stays legal (D1). The message names the site and its type
    rather than only the concept, because one declared site is reached under several ground applications
    and may be cyclic under only some of them.
    """
    site = node.location_id[-2] if len(node.location_id) >= 2 else node.location_id[-1]
    return Expression(
        node.custom_type,
        node.provenance,
        FunctionArgumentAccessor.GET,
        node.default_expr,
        IllFormedExpression(
            f'the default of "{site}" ({node.custom_type}) can never be applied -- materialising it '
            f"requires materialising it again, so no finite value satisfies it"
        ),
    )


def build_resolved_instantiation_schema(
    declared_schema: CHSchemaNode,
    template_context_of_concept: TemplateContext,
    expr_type: InstantiatedType,
    constraint_validator: TypeTemplateInstantiationValidator,
    validator: ExpressionParserValidator,
    location_id: LocationId,
    cache_key: tuple[str, int],
    expansion_depth: int,
) -> CHSchemaNode:
    """
    The instantiation schema of ``expr_type``, substituted and with every ``default`` resolved, memoized
    per ``cache_key``.

    Templated and non-templated applications go through the same path -- the non-templated case merely has
    an empty substitution, and is copied rather than substituted. Before this existed, a non-templated
    ValueDomain's defaults were only ever parsed at definition time, and were therefore never checked for
    the expansion cycles below.
    """
    own_substitution = build_template_substitution(template_context_of_concept, expr_type)
    if own_substitution:
        resolved = substitute_schema(
            declared_schema, template_context_of_concept, expr_type, constraint_validator, location_id
        )
    else:
        resolved = _copy_schema(declared_schema)

    # Published before the defaults are resolved: see `put_resolved_instantiation_schema`. It is also
    # what stops a cycle of cross-schema references: `bind_cross_schema_references` below asks for the
    # target's resolved schema, and a chain that comes back round finds this entry -- structurally
    # complete already, since only the *defaults* are still outstanding.
    validator.put_resolved_instantiation_schema(cache_key, resolved)
    bind_cross_schema_references(resolved, validator, location_id, expansion_depth)
    _report_cross_schema_reference_cycle(resolved, location_id)

    # Registered, not resolved. A default is parsed the first time something materialises it, which is
    # what makes "already being resolved" (a cycle) distinguishable from "not resolved yet" (merely not
    # reached). Resolving everything up front cannot tell those apart, and every site would then need
    # re-checking once its siblings were done.
    for node in resolved.walk():
        if node.has_default and isinstance(node.custom_type, InstantiatedType):
            # The copy inherited whatever the *declared* node was parsed to, which was parsed without this
            # application's substitution. Drop it so it can not be mistaken for a resolved value.
            node.parsed_default_expr = None
            # The declaring concept's context, not this application's and not the empty one: the
            # `default` is *its* text, and it may name its own template variables.
            validator.register_default_site(
                node, template_context_of_concept, own_substitution or None, expansion_depth + 1
            )
    return resolved


def resolved_instantiation_schema_of(
    target_type: InstantiatedType,
    schema_index: int,
    validator: ExpressionParserValidator,
    location_id: LocationId,
    expansion_depth: int,
) -> CHSchemaNode:
    """
    The target application's own resolved schema: substituted for *its* arguments, defaults registered.

    The same memo `_check_instantiation_schema` uses, so a schema referenced from three places is built
    once and every reference lands on the same nodes -- which is what keeps the default sites under a
    referenced fragment registered exactly once, by the application that owns them.
    """
    schemas = validator.get_if_has_instantiation_schema(target_type)
    assert schemas is not None and schema_index < len(schemas), (target_type, schema_index)
    cache_key = (target_type.full_name, schema_index)
    cached = validator.get_resolved_instantiation_schema(cache_key)
    if cached is not None:
        return cached
    return build_resolved_instantiation_schema(
        schemas[schema_index][1],
        validator.get_template_context(target_type.clean_name),
        target_type,
        validator.get_type_template_instantiation_validator(),
        validator,
        location_id,
        cache_key,
        expansion_depth,
    )


def _report_cross_schema_reference_cycle(resolved: CHSchemaNode, location_id: LocationId) -> None:
    """
    The same well-formedness rule as `_report_reference_cycle`, once the ``#ch#`` references are bound.

    `parse_schema` runs that check on one schema in isolation, which is everything it can see: a
    cross-schema reference has no target until the application it names is resolved. So the check runs a
    second time here, over the same edge relation, now that `ref_resolved` is filled in on both kinds --
    and it is the *outer* build that sees a mutual pair whole, since the inner one ran while this tree's
    own references were still unbound.

    A cycle that crosses schemas is no more satisfiable than one inside a single schema: ``A``'s ``allOf``
    reaching ``B`` whose ``allOf`` reaches ``A`` again applies both to the same value forever. It is
    distinct from the *reference resolution* cycle the memo already handles, which is about building the
    schemas rather than applying them.
    """
    cycle = find_reference_cycle(resolved)
    if cycle is None:
        return
    raise CHSemanticError(
        f"The schema at {cycle[0].location_id} can never be applied: applying it requires applying it "
        f"again, with none of the value consumed in between."
        f"\n\tThe cycle runs {describe_reference_cycle(cycle)}.",
        location_id=location_id,
        part=PathPart.VALUE,
    )


def bind_cross_schema_references(
    resolved: CHSchemaNode,
    validator: ExpressionParserValidator,
    location_id: LocationId,
    expansion_depth: int,
) -> None:
    """
    Point every ``#ch#`` reference of a freshly resolved schema at a node of the *target's* resolved schema.

    Not at the target's **declaration**, which is the whole reason this happens here rather than in the
    static pass that validated these references. A declaration is the wrong thing to point at twice over,
    and both were measured on the local-reference version of this bug:

    * a templated target's nodes still carry its own template variables, so the value would be checked
      against ``Box:T`` rather than against ``Integer``;
    * a ``default`` on the declaration was never registered for any application, so materialising it would
      reach a site nothing ever resolved.

    Pointing into the target's resolved schema gets both right, and gets them right *once*: the schema is
    memoized per application, so the node a reference lands on is the same node the target's own values are
    checked against.

    Every reference here has already been validated by `check_schema_references_in_concept_hierarchy`, so a
    failure to resolve now is an internal inconsistency rather than an author's mistake.
    """
    for node in resolved.walk():
        reference = node.cross_reference
        if reference is None:
            continue
        target_type = validator.create_instantiated_type(reference.type_name, location_id)
        assert isinstance(target_type, InstantiatedType), reference.written
        target_schema = resolved_instantiation_schema_of(
            target_type, reference.schema_index or 0, validator, location_id, expansion_depth
        )
        referenced, failure = resolve_schema_pointer(target_schema, list(reference.pointer))
        assert referenced is not None, f"{reference.written} was validated but does not resolve: {failure}"
        node.ref_resolved = referenced


def parse_expression(
    json_value: object,
    expr_type: TypeValue,
    expr_provenance: FunctionArgumentProvenance | ValueDomainArgumentProvenance,
    expr_access: FunctionArgumentAccessor | FunctionResultAccessor,
    validator: ExpressionParserValidator,
    location_id: LocationId,
    parse_template_expressions_without_type_checks: bool = False,
    template_substitution: dict[str, ConceptHierarchyTemplateArgument] | None = None,
    expansion_depth: int = 0,
    function_interpretation: FunctionInterpretation = FunctionInterpretation.UNSPECIFIED,
    confidence_place: ConfidencePlace = ConfidencePlace.NONE,
) -> Expression:
    """
    ``template_substitution`` is ``None`` in the ordinary case. It is set when this expression is being
    reparsed under a ground type application, and maps the enclosing concept's template variables to that
    application's arguments; it is applied wherever a type or a literal is created *from source text*.

    ``expansion_depth`` counts nested *default* expansions only -- supplied values are bounded by the
    finite JSON they came from, defaults are not.
    """
    depth_limit = validator.get_default_expansion_depth_limit()
    if expansion_depth > depth_limit:
        raise CHSemanticError(
            f"Default expansion is more than {depth_limit} levels deep at {expr_type}, and is still "
            f"producing new values. Either it does not terminate, or the limit is too low -- raise "
            f'"{ConceptHierarchyDefinition.metadata_expansion_depth_limit_for_default_instantiation_expressions}" in '
            f"the Concept Hierarchy metadata.",
            location_id=location_id,
            part=PathPart.VALUE,
        )
    if isinstance(expr_provenance, ValueDomainArgumentProvenance):
        expr_provenance = FunctionArgumentProvenance(expr_provenance.value)
    if isinstance(expr_access, FunctionResultAccessor):
        expr_access = (
            FunctionArgumentAccessor.GET if expr_access == FunctionResultAccessor.GET else FunctionArgumentAccessor.MOD
        )
    if confidence_place != ConfidencePlace.NONE and is_marked_expression(json_value, CONFIDENCE_MARKER):
        return _parse_confidence_expression(
            json_value,
            expr_type,
            expr_provenance,
            expr_access,
            validator,
            location_id,
            confidence_place,
            template_substitution,
            expansion_depth,
        )
    try:
        expr_candidate_value = _parse_syntax_of_expression(
            json_value,
            expr_type,
            validator,
            location_id,
            True,
            parse_template_expressions_without_type_checks,
            template_substitution,
            expansion_depth,
            function_interpretation,
        )
    except RecursionError:
        # The interpreter's own stack runs out long before `depth_limit` does -- one expansion level costs
        # a dozen-odd Python frames -- and a bare RecursionError says nothing about the hierarchy. Convert
        # it here rather than where the depth is counted: by the time it reaches an outermost call the
        # frames below have unwound, so building this message is safe, which it would not be deeper down.
        if expansion_depth != 0:
            raise
        raise CHSemanticError(
            f"Ran out of stack while parsing this expression of type {expr_type}. Either a value is nested "
            f"extremely deeply, or its instantiation defaults expand without terminating; the configured "
            f'"{ConceptHierarchyDefinition.metadata_expansion_depth_limit_for_default_instantiation_expressions}" of '
            f"{depth_limit} was never reached, so it is above what the interpreter can support.",
            location_id=location_id,
            part=PathPart.VALUE,
        ) from None
    expression = Expression(expr_type, expr_provenance, expr_access, json_value, expr_candidate_value)
    # The static-semantic rules of `documentation/[CH].md` 10.3, which the expression asks itself -- see
    # `Expression.static_semantic_violation`. Asked here rather than written here so that the other
    # constructions of an `Expression` are held to the same rules instead of assuming the unconstrained pair.
    violation = expression.static_semantic_violation()
    if violation is not None:
        expression.value = IllFormedExpression(violation)
    return expression


def _parse_unknown_value(
    type_name: object,
    expr_type: TypeValue,
    validator: ExpressionParserValidator,
    location_id: LocationId,
    template_substitution: dict[str, ConceptHierarchyTemplateArgument] | None,
) -> ExpressionValue:
    if not isinstance(type_name, str):
        return IllFormedExpression(f'An unknown value must name its Type: {{"{UNKNOWN_VALUE_MARKER}": "<Type>"}}')
    template_context = validator.get_current_template_context()
    try:
        value_type = validator.create_possibly_template_dependent_type(type_name, location_id)
        if template_substitution:
            value_type = substitute_template_variables_in_value(
                value_type,
                template_substitution,
                template_context,
                TemplateContext("global"),
                validator.get_type_template_instantiation_validator(),
                location_id,
            )
        if not _check_if_subtype(validator, value_type, expr_type, template_context, location_id):
            return IllFormedExpression(f"The unknown value's Type {value_type} is not a subtype of {expr_type}")
    except CHSemanticError as e:
        return IllFormedExpression(f"Invalid Type {type_name!r} of an unknown value: {e.args[0]}")
    return UnknownValueExpression(value_type, value_type != expr_type)


_TIMESTAMP_PATTERN = re.compile(
    r"(s:)?(\d{2}\.\d{2}\.\d{4} \d{2}:\d{2}:\d{2}|\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}(:\d{9})?)"
)


def _parse_confidence_expression(
    json_value: dict,
    expr_type: TypeValue,
    expr_provenance: FunctionArgumentProvenance,
    expr_access: FunctionArgumentAccessor,
    validator: ExpressionParserValidator,
    location_id: LocationId,
    confidence_place: ConfidencePlace,
    template_substitution: dict[str, ConceptHierarchyTemplateArgument] | None,
    expansion_depth: int,
) -> Expression:

    def result(value: ExpressionValue) -> Expression:
        return Expression(expr_type, expr_provenance, expr_access, json_value, value)

    def failed(reason: str) -> Expression:
        return result(IllFormedExpression(f'Invalid "{CONFIDENCE_MARKER}" expression: {reason}'))

    def parse(key: str, value_type: TypeValue, provenance=FunctionArgumentProvenance.ANY, access=None) -> Expression:
        return parse_expression(
            content[key],
            value_type,
            provenance,
            access or FunctionArgumentAccessor.GET,
            validator,
            location_id + [CONFIDENCE_MARKER, key],
            template_substitution=template_substitution,
            expansion_depth=expansion_depth,
        )

    def parse_standard(key: str, serialization: str) -> Expression | str:
        value_type = validator.get_standard_serialization_type(serialization, location_id)
        if value_type is None:
            return (
                f'"{key}" is not a standard {serialization}, and no ValueDomain is associated with the standard '
                f'serialization "{serialization}"'
            )
        expression = parse(key, value_type)
        return expression if expression.is_valid else f'"{key}": {expression.value.reason}'

    content = json_value[CONFIDENCE_MARKER]
    allowed_keys = {"value", "confidence"} | (
        {"lastMeasured"} if confidence_place == ConfidencePlace.PROPERTY else set()
    )
    if not isinstance(content, dict) or "value" not in content or not set(content) <= allowed_keys:
        return failed(f'expected an object with "value" and optionally {sorted(allowed_keys - {"value"})}')
    value = parse("value", expr_type, expr_provenance, expr_access)
    if not value.is_valid:
        return failed(value.value.reason)
    if isinstance(value.value, UnknownValueExpression):
        return failed(f'"value" must be a literal, not a {value.value.kind_name}')
    if expr_provenance in (FunctionArgumentProvenance.ADDR, FunctionArgumentProvenance.RESET_ADDR):
        return failed(f"a copy can not satisfy the {expr_provenance.value} provenance of this place")
    # a variable or an evaluation has a confidence of its own, which "confidence" would silently replace
    is_literal = not isinstance(value.value, (Variable, FunctionEvaluation))
    if not is_literal and "confidence" not in content:
        return failed(f'"confidence" is mandatory when the value is a {value.value.kind_name}')

    confidence = content.get("confidence", 1)
    if isinstance(confidence, (int, float)) and not isinstance(confidence, bool):
        if not 0 <= confidence <= 1:
            return failed(f'"confidence" {confidence} is not in [0, 1]')
    else:
        confidence = parse_standard("confidence", "number")
        if isinstance(confidence, str):
            return failed(confidence)
    last_measured = content.get("lastMeasured")
    if "lastMeasured" in content and not (
        isinstance(last_measured, str) and _TIMESTAMP_PATTERN.fullmatch(last_measured)
    ):
        last_measured = parse_standard("lastMeasured", "timestamp")
        if isinstance(last_measured, str):
            return failed(last_measured)
    return result(ConfidenceExpression(value, confidence, last_measured))


def get_expression_value(
    json_value: object,
    expr_type: TypeValue,
    validator: ExpressionParserValidator,
    location_id: LocationId,
) -> ExpressionValue:
    """The expression as far as its syntax is parsed (not its subexpressions): enough for its type and provenance."""
    if is_marked_expression(json_value, CONFIDENCE_MARKER):
        content = json_value[CONFIDENCE_MARKER]
        if isinstance(content, dict) and "value" in content:
            json_value = content["value"]
    return _parse_syntax_of_expression(json_value, expr_type, validator, location_id, recursively_parse=False)


def get_expression_type(
    json_value: object,
    expr_type: TypeValue,
    validator: ExpressionParserValidator,
    location_id: LocationId,
) -> TypeValue | None:
    return get_expression_value(json_value, expr_type, validator, location_id).value_type


def _parse_syntax_of_expression(
    json_value: object,
    expr_type: TypeValue,
    validator: ExpressionParserValidator,
    location_id: LocationId,
    recursively_parse: bool = True,
    parse_template_expressions_without_type_checks: bool = False,
    template_substitution: dict[str, ConceptHierarchyTemplateArgument] | None = None,
    expansion_depth: int = 0,
    function_interpretation: FunctionInterpretation = FunctionInterpretation.UNSPECIFIED,
) -> ExpressionValue:
    expr_template_context = validator.get_current_template_context()
    # A literal template variable stands for a value, not a type, so it is substituted in the JSON itself
    # and then interpreted from scratch -- under `N := 3` the string "N" *becomes* the literal 3, and the
    # expression changes class from LiteralTemplateVariableValue to InstExpression.
    value_is_a_substituted_literal = False
    if template_substitution is not None and isinstance(json_value, str):
        substituted_literal: ConceptHierarchyTemplateArgument | None = template_substitution.get(json_value)
        if isinstance(substituted_literal, LiteralValue):
            json_value = substituted_literal.convert_to_value()
            value_is_a_substituted_literal = True

    assert isinstance(expr_type, TYPE_VALUE_IS_INSTANCE_CHECK)
    if isinstance(expr_type, (ConceptHierarchyVariadicGroup, LiteralValue, ExpandedVariadicTemplateVariable)):
        raise RuntimeError(f"Can't parse an expression of type {expr_type}")

    is_expr_type_template_variable = isinstance(expr_type, TemplateVariable)
    if is_expr_type_template_variable:
        assert expr_template_context.has_template_variable(expr_type.clean_name), expr_type.full_name
    is_expr_type_template_containing = isinstance(expr_type, TemplateDependentType)
    is_expr_type_ground = isinstance(expr_type, InstantiatedType)
    assert is_expr_type_template_variable + is_expr_type_template_containing + is_expr_type_ground == 1

    if is_marked_expression(json_value, UNKNOWN_VALUE_MARKER):
        return _parse_unknown_value(
            json_value[UNKNOWN_VALUE_MARKER], expr_type, validator, location_id, template_substitution
        )
    if is_marked_expression(json_value, CONFIDENCE_MARKER):
        return IllFormedExpression(
            f'"{CONFIDENCE_MARKER}" is only allowed for Function arguments, global variables and instance properties'
        )

    if not parse_template_expressions_without_type_checks and not is_expr_type_ground:
        return TemplateDependentExpression()
        # TODO: how do I select the correct instantiation formula from the list of template-constraints?
        #   - if the expression type is fully instantiated => verify constraints => check first matching instantiation
        #   - if the expression type depends on templates:
        #       - if there is a single instantiation (i.e. no template-dependent instantiation) => validate against it
        #       - if there are multiple instantiations
        #           - if at least one instantiation matches the constraints => do not verify the constraints yet
        #             (add the list of possible instantiation schemas, the
        #           - if no instantiation could ever match the constraints => proceed as if there is no instantiation
        #             defined, but signal that there are instantiation schemas that do not match the expected type
        # TODO: validate literal formula; if formula is not validated -> raise CHSemanticError

    # A `Narrow` and an `FEval` must be single-key JSON objects.
    len_content_keys = len(json_value) if isinstance(json_value, dict) else None

    expr_value_res = _parse_syntax_of_expression_with_instantiated_type(
        json_value,
        expr_type,
        validator,
        location_id,
        recursively_parse,
        parse_template_expressions_without_type_checks,
        function_interpretation,
        len_content_keys,
        template_substitution,
        expansion_depth,
        value_is_a_substituted_literal,
    )
    assert isinstance(expr_type, TemplateVariable) or len(expr_value_res) == 1, f"{expr_type} - {expr_value_res!r}"
    if isinstance(expr_type, TemplateVariable):
        if len(expr_value_res) == 1:
            expr_res = expr_value_res[0]
        else:
            expr_res = VerifiedTemplateDependentExpression(expr_value_res)
    else:
        expr_res = expr_value_res[0]
    return expr_res


def _can_be_subtype_of_instantiated(
    type_to_be_checked: TypeValue,
    instantiated_type: InstantiatedType,
    validator: ExpressionParserValidator,
    template_context: TemplateContext,
    location_id: LocationId,
) -> bool:
    """
    Whether ``type_to_be_checked`` -- possibly a template variable or a template-dependent type such as
    ``Add<T>`` -- can be a subtype of the instantiated ``instantiated_type``.

    Examples: ``Add<T>`` is a subtype of ``Function``, and ``Increment<T>`` is a subtype of ``Add<Number>``
    if and only if ``T`` is ``Number``.
    """
    return _check_if_subtype(validator, type_to_be_checked, instantiated_type, template_context, location_id)


@dataclass(frozen=True)
class InstantiationSearch:
    """
    The outcome of searching a type's ``instantiation`` for a group that accepts a value.

    ``parsed`` is ``None`` when the type declares no instantiation schema at all (an abstract type).
    ``groups`` records every group that was tried, matched or not, so that a failure can say *why* --
    which constraints the type application did not satisfy, and how the one it did satisfy rejected the
    value.
    """

    parsed: ParsedValue | None
    errors: tuple[ConceptHierarchyError, ...] = ()
    groups: tuple[ConstraintGroupAttempt, ...] = ()


def _parse_syntax_of_expression_with_instantiated_type(
    json_value: object,
    expr_type: TypeValue,
    validator: ExpressionParserValidator,
    location_id: LocationId,
    recursively_parse: bool,
    parse_template_expressions_without_type_checks: bool,
    function_interpretation_from_caller: FunctionInterpretation,
    len_content_keys: int,
    template_substitution: dict[str, ConceptHierarchyTemplateArgument] | None = None,
    expansion_depth: int = 0,
    value_is_a_substituted_literal: bool = False,
) -> list[ExpressionValue]:
    expr_template_context = validator.get_current_template_context()
    expressions_res: list[ExpressionValue] = []
    attempts: list[ExpressionAttempt] = []
    """Every alternative that was applicable to this value and was rejected; see IllFormedExpression."""

    def ensure_expression_invariant(_expressions_res: list[ExpressionValue], _expr_type: TypeValue) -> bool | None:
        assert isinstance(_expr_type, TYPE_VALUE_IS_INSTANCE_CHECK)
        # FIXME: Can TemplateDependentTypes contain multiple expression results?
        if isinstance(_expr_type, InstantiatedType):
            assert len(_expressions_res) <= 1
            return len(_expressions_res) == 1
        return None

    # Check `Narrow` and `FEval` expressions.
    # The FunctionInterpretation handed down by the caller already applies to *this* value.
    intended_expression_interpretation = function_interpretation_from_caller
    if len_content_keys == 1:
        assert isinstance(json_value, dict)
        key, value = get_items_of_single_entry_dict(json_value)
        # Verifying if key is a Concept Hierarchy type (a (non-literal) Template Variable and a Function or ValueDomain
        # type application) is done in _parse_expression_of_json_object -> parse_function_evaluation_expression
        is_concept_hierarchy_expression = not key.startswith("s:")
        if validator.is_template_variable(key) and validator.is_literal_template_variable(key):
            is_concept_hierarchy_expression = False

        if is_concept_hierarchy_expression:
            sub_expressions, intended_expression_interpretation = _parse_expression_of_json_object(
                key,
                value,
                expr_type,
                validator,
                location_id,
                recursively_parse,
                parse_template_expressions_without_type_checks,
                function_interpretation_from_caller,
                ensure_expression_invariant,
                attempts,
                template_substitution,
                expansion_depth,
            )
            if intended_expression_interpretation == FunctionInterpretation.EVALUATION and all(
                isinstance(x, IllFormedExpression) for x in sub_expressions
            ):
                sub_expressions = []
            expressions_res.extend(sub_expressions)
            if ensure_expression_invariant(expressions_res, expr_type):
                return expressions_res

    # An enclosing site has committed this JSON object to one reading, so the alternatives below may not offer another.
    # `EVALUATION` and `INSTANTIATION` are produced above, in the single-key block, and if they were not produced there
    # they cannot be produced at all -- so reaching here means the commitment cannot be honored.
    # `COMPOSITION` is the exception: a composition *is* an `Inst`, so it is produced
    # by the `Inst` alternative further down, and only when this site's type is a `FunctionComposition`.
    if function_interpretation_from_caller in {FunctionInterpretation.EVALUATION, FunctionInterpretation.INSTANTIATION}:
        committed_to = _commitment_description(function_interpretation_from_caller)
        why = _why_the_commitment_cannot_stand(
            function_interpretation_from_caller, expr_type, validator, expr_template_context, location_id
        )
        expressions_res.append(
            IllFormedExpression(
                f"The value must be a {committed_to}, but {expr_type} is expected at this position, and {why}",
                attempts=tuple(attempts),
            )
        )
        return expressions_res
    if function_interpretation_from_caller is FunctionInterpretation.COMPOSITION and not _is_a_function_composition(
        expr_type, validator, expr_template_context, location_id
    ):
        expressions_res.append(
            IllFormedExpression(
                f'The value must be a FunctionComposition (value was specified with "fComp:"), but {expr_type} is '
                f"expected at this position, and {expr_type} is not a FunctionComposition",
                attempts=tuple(attempts),
            )
        )
        return expressions_res

    # check Var expression
    #
    # A string that came from substituting a literal template variable is skipped here: it is a *value*,
    # and the alternatives below all interpret a string as a *name*. Letting them run means a string
    # literal whose text happens to match something in scope stops being that string -- `H<"one">` with a
    # variable `one` around parses as that variable, taking its type with it, and a dotted literal like
    # `"a.b"` is read as an instance property chain. A literal is classified by what it *is*, so only the
    # instantiation and defaultSerialization alternatives below apply to it.
    if isinstance(json_value, str) and not value_is_a_substituted_literal:
        assert expressions_res == []
        # Prioritize variables over template variables if there is a name clash!
        if validator.is_variable(json_value):
            if validator.is_template_variable(json_value):
                print(
                    f'[CH Warning] Prioritize variable "{json_value}" over template variable "{json_value}" in '
                    f"expression {json_value!r}"
                )
            var_type = validator.get_variable_type(json_value)
            var_scope = validator.get_variable_scope_index(json_value)
            if not isinstance(expr_type, InstantiatedType):
                return [PossibleVariableExpression(json_value, var_type, scope_index=var_scope)]
            elif isinstance(var_type, TemplateDependent):
                return [VariableWithTemplateType(json_value, var_type, scope_index=var_scope)]
            assert isinstance(var_type, InstantiatedType), f"{var_type} of type {str(type(var_type))}"
            if _check_if_subtype(validator, var_type, expr_type, expr_template_context, location_id):
                return [
                    Variable(
                        json_value,
                        var_type,
                        var_type != expr_type,
                        scope_index=var_scope,
                        is_read_only=validator.is_read_only_variable(json_value),
                    )
                ]
            else:
                reason = f"Type {var_type} of variable {json_value} is not a subtype of {expr_type}!"
                attempts.append(ExpressionAttempt(ExpressionKind.VARIABLE, reason, tried_type=var_type))
                return [IllFormedExpression(reason, tuple(attempts))]
        else:
            possible_instance_property_chain = json_value.split(".")
            if len(possible_instance_property_chain) <= 1 or not validator.is_variable(
                possible_instance_property_chain[0]
            ):
                # Not a variable, and not a chain rooted at one. Record both, so that a string matching
                # nothing says which kinds of name were looked for rather than only that it matched none.
                attempts.append(
                    ExpressionAttempt(
                        ExpressionKind.VARIABLE, f'"{json_value}" is not a variable of this Concept Hierarchy'
                    )
                )
                if len(possible_instance_property_chain) > 1:
                    attempts.append(
                        ExpressionAttempt(
                            ExpressionKind.INSTANCE_PROPERTY_CHAIN,
                            f'"{possible_instance_property_chain[0]}" is not a variable, so "{json_value}" is not '
                            f"an instance property chain",
                        )
                    )
                if not validator.is_template_variable(json_value):
                    attempts.append(
                        ExpressionAttempt(
                            ExpressionKind.LITERAL_TEMPLATE_VARIABLE,
                            f'"{json_value}" is not a template variable in this context',
                        )
                    )
            if len(possible_instance_property_chain) > 1 and validator.is_variable(possible_instance_property_chain[0]):
                # Validate that the instance property chain is actually a property chain.
                types_in_property_chain = [validator.get_variable_type(possible_instance_property_chain[0])]
                # The chain is rooted at its first name, so that is the reference whose scope it has.
                var_scope = validator.get_variable_scope_index(possible_instance_property_chain[0])
                for index, prop in enumerate(possible_instance_property_chain[1:]):
                    # The below raises a CHSemanticError if:
                    #  - instance_type is not a subtype of InstanceBase
                    #  - prop_name is not a property/function of the type represented by instance_type
                    prop_type = validator.get_type_of_instance_property_or_function(
                        ".".join(possible_instance_property_chain[: index + 1]),
                        types_in_property_chain[-1],
                        prop,
                        location_id,
                    )
                    types_in_property_chain.append(prop_type)
                var_type = types_in_property_chain[-1]
                assert isinstance(var_type, InstantiatedType)
                if isinstance(expr_type, TemplateDependent):
                    return [PossibleVariableExpression(json_value, var_type, scope_index=var_scope)]
                if _check_if_subtype(validator, var_type, expr_type, expr_template_context, location_id):
                    return [
                        InstancePropertyChain(
                            possible_instance_property_chain,
                            types_in_property_chain,
                            var_type != expr_type,
                            scope_index=var_scope,
                        )
                    ]
                else:
                    reason = f"Type {var_type} of instance property chain {json_value} is not a subtype of {expr_type}!"
                    attempts.append(
                        ExpressionAttempt(ExpressionKind.INSTANCE_PROPERTY_CHAIN, reason, tried_type=var_type)
                    )
                    return [IllFormedExpression(reason, tuple(attempts))]
            elif validator.is_template_variable(json_value):
                if not validator.is_literal_template_variable(json_value):
                    raise CHSemanticError(
                        f"Can not use a type template variable in an expression as a variable. Found {json_value}",
                        location_id=location_id,
                    )
                # check to see whether the template parameter's literal type is a registered defaultSerialization!
                literal_constraint_type = validator.get_literal_template_var_constraint(json_value)
                assert literal_constraint_type in NonTypeTemplateConstraintFormula.ALL_CONSTRAINT_TYPES
                match literal_constraint_type:
                    case NonTypeTemplateConstraintFormula.BOOLEAN:
                        value_type_str = "boolean"
                    case NonTypeTemplateConstraintFormula.INTEGER:
                        value_type_str = "integer"
                    case NonTypeTemplateConstraintFormula.NUMBER:
                        value_type_str = "number"
                    case NonTypeTemplateConstraintFormula.STRING:
                        value_type_str = "string"
                    case _:
                        raise RuntimeError(
                            f'Unknown constraint type "{literal_constraint_type}" of template variable "{json_value}"'
                        )
                type_name_str = validator.get_default_serialization_concept_name_for(value_type_str)
                if type_name_str is not None:
                    ch_value_type = validator.create_instantiated_type(type_name_str, location_id)
                    assert ch_value_type is not None
                    if _check_if_subtype(validator, ch_value_type, expr_type, expr_template_context, location_id):
                        return [LiteralTemplateVariableValue(json_value, ch_value_type, ch_value_type != expr_type)]
                    else:
                        reason = (
                            f"The type of the literal template variable {json_value} (matched via default "
                            f"serialization to {ch_value_type}) is not a subtype of {expr_type}!"
                        )
                        attempts.append(
                            ExpressionAttempt(
                                ExpressionKind.LITERAL_TEMPLATE_VARIABLE, reason, tried_type=ch_value_type
                            )
                        )
                        return [IllFormedExpression(reason, tuple(attempts))]
                else:
                    reason = (
                        f'The literal constraint "{literal_constraint_type}" of "{json_value}" does not have a '
                        f'matching registered "{ValueDomainDefinition.value_domain_default_serialization}" '
                        f"({value_type_str})!"
                    )
                    attempts.append(ExpressionAttempt(ExpressionKind.LITERAL_TEMPLATE_VARIABLE, reason))
                    return [IllFormedExpression(reason, tuple(attempts))]

    # check Inst expression (abstract Types do not have instantiation schemas)
    #
    # Skipped for a substituted literal, like the name alternatives above: a literal template argument is
    # recognized *only* by defaultSerialization. Letting it match an instantiation schema as well would
    # make the same literal mean different things at different sites -- `"s:hello"` would be a `String`
    # built from String's schema at one site and a defaultSerialized `String` at another -- and would give
    # a literal a structural reading it was never meant to have.
    if value_is_a_substituted_literal:
        pass
    elif isinstance(expr_type, TemplateVariable):
        expressions_res.append(PossibleInstExpression())
    else:
        inst_res = _check_instantiation_schema(
            json_value,
            expr_type,
            validator,
            location_id,
            template_substitution,
            expansion_depth,
            intended_expression_interpretation,
        )
        if inst_res.parsed is not None and inst_res.parsed.is_valid():
            # Whether this instantiation is *decided* (= fully parsed & not template-dependent) is not determined here.
            # A value, that met a node whose keyword is still an unbound literal template variable, passed that node
            # unchecked, and `InstExpression.is_template_dependent` reads that off the parsed value.
            # Template dependence is a property of what was parsed, not of which class was chosen.
            # Saving this value as `InstExpression` also keeps the parse tree, which `PossibleInstExpression` discards.
            expressions_res.append(InstExpression(inst_res.parsed, expr_type, is_strict_subtype=False))
            if ensure_expression_invariant(expressions_res, expr_type):
                return expressions_res
        attempts.append(_instantiation_attempt(ExpressionKind.INSTANTIATION, expr_type, inst_res))

    # check DS (default serialization) expression (abstract Types do not have a defaultSerialization)
    value_type_str = get_json_type_as_string(json_value, location_id)
    type_name_str = validator.get_default_serialization_concept_name_for(value_type_str)
    if type_name_str is None:
        attempts.append(
            ExpressionAttempt(
                ExpressionKind.DEFAULT_SERIALIZATION,
                f'no concept of this Concept Hierarchy registers a "'
                f'{ValueDomainDefinition.value_domain_default_serialization}" for the JSON type '
                f'"{value_type_str}"',
            )
        )
    else:
        ch_value_type = validator.create_instantiated_type(type_name_str, location_id)
        assert ch_value_type is not None
        if isinstance(expr_type, TemplateVariable):
            expressions_res.append(PossibleInstExpression(ch_value_type))
        elif isinstance(expr_type, InstantiatedType) and _check_if_subtype(
            validator, ch_value_type, expr_type, expr_template_context, location_id
        ):
            expressions_res.append(
                DefaultSerializationExpression(ch_value_type, json_value, ch_value_type != expr_type)
            )
            if ensure_expression_invariant(expressions_res, expr_type):
                return expressions_res
        else:
            attempts.append(
                ExpressionAttempt(
                    ExpressionKind.DEFAULT_SERIALIZATION,
                    f'the JSON type "{value_type_str}" serializes to {ch_value_type}, which is not a subtype '
                    f"of {expr_type}",
                    tried_type=ch_value_type,
                )
            )

    if isinstance(expr_type, InstantiatedType) and expressions_res == []:
        expressions_res.append(
            IllFormedExpression(
                f"Could not match a valid {expr_type} expression to value {json_value}", tuple(attempts)
            )
        )
    return expressions_res


def _instantiation_attempt(
    kind: ExpressionKind, tried_type: TypeValue, search: InstantiationSearch
) -> ExpressionAttempt:
    """Turn a failed :func:`_check_instantiation_schema` search into one attempt of the explanation trace."""
    if search.parsed is None:
        return ExpressionAttempt(kind, f"{tried_type} is abstract: it declares no instantiation schema", tried_type)
    # `search.errors` is the matched group's error list, which its own ConstraintGroupAttempt already
    # carries -- passing it as `schema_errors` too would render every schema error twice.
    return ExpressionAttempt(
        kind,
        f"the value does not satisfy the instantiation schema of {tried_type}",
        tried_type=tried_type,
        constraint_groups=search.groups,
    )


def _is_a_function_composition(
    expr_type: TypeValue,
    validator: ExpressionParserValidator,
    template_context: TemplateContext,
    location_id: LocationId,
) -> bool:
    """Whether ``expr_type`` is a `FunctionComposition`, in a hierarchy that declares one at all."""
    if not validator.is_concept("FunctionComposition"):
        return False
    composition = validator.create_instantiated_type("FunctionComposition", location_id)
    return bool(_check_if_subtype(validator, expr_type, composition, template_context, location_id))


def _check_instantiation_schema(
    expr_value: object,
    expr_type: InstantiatedType,
    validator: ExpressionParserValidator,
    location_id: LocationId,
    template_substitution: dict[str, ConceptHierarchyTemplateArgument] | None = None,
    expansion_depth: int = 0,
    function_interpretation: FunctionInterpretation = FunctionInterpretation.UNSPECIFIED,
) -> InstantiationSearch:
    expr_template_context = validator.get_current_template_context()
    instantiation_schema = validator.get_if_has_instantiation_schema(expr_type)
    if instantiation_schema is None or len(instantiation_schema) == 0:
        assert validator.is_type_abstract(expr_type), (
            f'It can\'t be that there is no instantiation schema defined for a non-abstract ValueDomain "{expr_type}"!'
        )
        return InstantiationSearch(None)
    groups: list[ConstraintGroupAttempt] = []
    for i, (type_application_constraint, schema_to_match) in enumerate(instantiation_schema):
        assert schema_to_match.schema_owner == expr_type.clean_name
        type_template_instantiation_validator = validator.get_type_template_instantiation_validator()
        found_matching_schema = type_application_constraint is None
        constraint_errors: list[ConceptHierarchyError] = []
        if not found_matching_schema:
            constraint_errors = validate_type_against_constraint_formula(
                type_application_constraint,
                expr_type,
                TemplateContextDeterminator(expr_template_context),
                type_template_instantiation_validator,
                location_id,
            )
            found_matching_schema = len(constraint_errors) == 0
        if not found_matching_schema:
            groups.append(
                ConstraintGroupAttempt(type_application_constraint, matched=False, errors=tuple(constraint_errors))
            )
            continue
        # Substitute this application's template arguments and resolve the schema's own defaults, once.
        expr_type_template_context = validator.get_template_context(expr_type.clean_name)
        cache_key = (expr_type.full_name, i)
        substituted_schema_to_match = validator.get_resolved_instantiation_schema(cache_key)
        if substituted_schema_to_match is None:
            substituted_schema_to_match = build_resolved_instantiation_schema(
                schema_to_match,
                expr_type_template_context,
                expr_type,
                type_template_instantiation_validator,
                validator,
                location_id,
                cache_key,
                expansion_depth,
            )
        # The *caller's* mapping, not `own_substitution`: `expr_value` is text from the enclosing
        # expression and names the enclosing concept's variables.
        parsed, errors = validator.validate_value_against_schema(
            substituted_schema_to_match,
            expr_value,
            location_id,
            template_substitution,
            expansion_depth,
            function_interpretation,
        )
        # A `COMPOSITION` at a site that *is* a `FunctionComposition` is honored by this match:
        # the composition is the `Inst` being built here, not a leaf inside it.
        # Everywhere else, the reading has to be found at a leaf, which is what `_consumed_as` looks for.
        instantiates_the_composition_itself = (
            function_interpretation is FunctionInterpretation.COMPOSITION
            and _is_a_function_composition(expr_type, validator, expr_template_context, location_id)
        )
        if (
            not errors
            and not instantiates_the_composition_itself
            and not _consumed_as(parsed, location_id, function_interpretation)
        ):
            # A commitment is only *honored* at a custom-type leaf, and a schema can match without ever
            # reaching one -- a boolean schema (which is what a ValueDomain with no `instantiation`
            # declares), or a structural one that happens to fit. Such a match would accept the value while
            # silently ignoring what the author asked for, so it is checked rather than assumed.
            #
            # The check is not "does that reading appear somewhere below": a *composition* holds an
            # evaluation too (`"properties": "args"` stores it), and an argument of the value may be one,
            # so either would answer yes for the wrong value. What must be true is that the node standing
            # at *this* location -- the value the marker was written on -- is that reading. Depth is not a
            # factor: `$ref` and the composite keywords keep the location, and only a property or item
            # descent changes it, so the consumer is always exactly here however many nodes were crossed.
            err = CHSemanticError(
                f"The value is committed to being a {_commitment_description(function_interpretation)}, "
                f"but the instantiation schema of {expr_type} accepted it without reading it as one",
                location_id=location_id,
                part=PathPart.VALUE,
            )
            # Recorded *on the parsed node*, not by returning `parsed=None`: that return means "this type
            # declares no instantiation", and `_instantiation_attempt` renders it as "is abstract" -- which
            # would mislabel every rejection this check makes. An error on the node makes
            # `ParsedValue.is_valid()` False, which is the signal the caller actually reads.
            parsed.errors.append(err)
            errors = [*errors, err]
        groups.append(ConstraintGroupAttempt(type_application_constraint, matched=True, errors=tuple(errors)))
        return InstantiationSearch(parsed, tuple(errors), tuple(groups))
    raise RuntimeError(f"There should always be a fallback matching schema... This was not reached at {expr_type}!")


def _commitment_description(interpretation: FunctionInterpretation) -> str:
    """How a decided interpretation is named in a refusal. Shared, so both refusals word it alike."""
    return {
        FunctionInterpretation.EVALUATION: "Function evaluation",
        FunctionInterpretation.COMPOSITION: "FunctionComposition",
        FunctionInterpretation.INSTANTIATION: "Function instantiation",
    }[interpretation]


def _why_the_commitment_cannot_stand(
    interpretation: FunctionInterpretation,
    expr_type: TypeValue,
    validator: ExpressionParserValidator,
    template_context: TemplateContext,
    location_id: LocationId,
) -> str:
    """
    The condition an author would have to satisfy for ``interpretation`` to stand where `expr_type` is.

    "does not accept one" says only that something was refused. What the author needs is the rule that was
    applied, because it is the rule that tells them whether to change the marker, the Function, or the
    site. `expr_type` here is the type expected at the *position being tried* -- often a leaf of some
    ValueDomain's instantiation schema rather than the type written at the site -- so the message says
    "at this position" rather than naming the site's own type, which is not what was checked.
    """
    if interpretation is FunctionInterpretation.COMPOSITION:
        return f"a composition stands only where a FunctionComposition is expected, and {expr_type} is not one"
    if interpretation is FunctionInterpretation.INSTANTIATION:
        return f"the Function value stands here only if that Function is a subtype of {expr_type}"
    reason = f"an evaluation stands here only if the Function's result type is a subtype of {expr_type}"
    if _is_a_function_composition(expr_type, validator, template_context, location_id):
        # Worth spelling out, because here the condition is not merely unmet, it is unmeetable: Section 9.4
        # forbids a `"res"` that is a `FunctionComposition`, so no evaluation whatsoever qualifies.
        reason += ", which no Function's is -- no Function may return a FunctionComposition"
    return reason


def _reading_that_honors(interpretation: FunctionInterpretation) -> Callable[[ExpressionValue], bool] | None:
    """
    What an expression must *be* for ``interpretation`` to have been honored, or ``None`` if anything is.

    `NOT_AN_EVALUATION` is the ``None`` case, and deliberately: it says only what the value is *not*, and
    more than one reading satisfies that, so there is no single kind to insist on. A marker is never that
    vague, which is why every other decided value has an entry here.

    A `NarrowExpression` *is* an `InstExpression`, so `COMPOSITION` excludes it explicitly: a composition
    and an instantiation of the same Function are the two readings this mechanism exists to separate, and a
    check that accepted either would separate nothing.
    """
    if interpretation is FunctionInterpretation.EVALUATION:
        return lambda value: isinstance(value, FunctionEvaluation)
    if interpretation is FunctionInterpretation.INSTANTIATION:
        return lambda value: isinstance(value, NarrowExpression)
    if interpretation is FunctionInterpretation.COMPOSITION:
        return lambda value: isinstance(value, InstExpression) and not isinstance(value, NarrowExpression)
    return None


def _consumed_as(parsed: ParsedValue | None, location_id: LocationId, interpretation: FunctionInterpretation) -> bool:
    """
    Whether the retained parse holds, **at** ``location_id``, the reading ``interpretation`` asked for.

    Only retained nodes are walked, so a trial branch that read the value the right way and then lost does
    not count. Matching on the location is what makes this exact: a nested evaluation, and the one a
    composition keeps in ``custom_args_evaluation``, both sit at a deeper location and are not this value.
    """
    honors = _reading_that_honors(interpretation)
    if honors is None:
        return True
    if parsed is None:
        return False
    for node in parsed.walk():
        if (
            isinstance(node, ParsedCustomValue)
            and node.location_id == location_id
            and node.expression is not None
            and honors(node.expression.value)
        ):
            return True
    return False


def get_json_type_as_string(json_value: object, location_id: LocationId) -> str:
    if json_value is None:
        return "null"
    if isinstance(json_value, bool):
        return "boolean"
    if isinstance(json_value, int):
        return "integer"
    if isinstance(json_value, float):
        return "number"
    if isinstance(json_value, str):
        return "string"
    if isinstance(json_value, dict):
        return "object"
    if isinstance(json_value, list):
        return "array"
    raise RuntimeError(
        "Impossible case that the json deserialization of a value produced a non-standard Python type ("
        f"{str(type(json_value))}); got {json_value} at {location_id}!"
    )


def _ground_unsupplied_argument_defaults_in_instantiated_context(
    f_name: str,
    f_type: InstantiatedType,
    all_arguments: set[str],
    unsupplied_arguments: set[str],
    f_substitution_mapping: dict[str, ConceptHierarchyTemplateArgument],
    f_template_context: TemplateContext,
    validator: ExpressionParserValidator,
    location_id: LocationId,
    attempts: list[ExpressionAttempt],
    expansion_depth: int,
) -> tuple[IllFormedExpression | None, dict[str, frozenset[str]], dict[str, Expression]]:
    """
    Check the defaults this call site leaves unsupplied, under *this* application's template arguments.

    A Function's declared defaults are in the position instantiation defaults were in before stage 1: they
    are parsed once, in the Function's own template context, with `T` standing for nothing in particular --
    so an argument of type `T` defaulting to something no `T` could ever be was accepted and never looked
    at again. Only an application decides it, and only a call site produces one.

    Grounding produces two things, and the second is not a by-product: the verdict, and the set of sibling
    arguments each default actually reads. That second set is what makes the acyclicity check complete --
    see `GroundedArgumentDefault.sibling_dependencies`.

    The parsed expression itself is deliberately **not** written into `FunctionEvaluation.arguments`. That
    dict means "what the call site wrote", and the acyclicity check derives ``supplied_arguments`` from it
    -- materialising defaults into it would tell that check every argument was supplied, and switch it off
    exactly where it is needed. It is cached on the validator instead, per application.

    Returns the failure to report (or ``None``), the grounded dependencies of every default it decided,
    and the expression each unsupplied argument fell back on -- which the caller keeps on the evaluation
    as `FunctionEvaluation.applied_defaults`. Every branch below records one, including the two that
    decide without reparsing: a default that needed no work is still a default this site applied.
    """
    expr_template_context = validator.get_current_template_context()
    dependencies: dict[str, frozenset[str]] = {}
    applied: dict[str, Expression] = {}
    to_ground: dict[str, object] = {}
    declaration_unparsed: set[str] = set()
    """The arguments whose *declaration* has no parse yet -- the only ones this pass can hand one back."""
    for argument in sorted(unsupplied_arguments):
        # A missing default here is not an omission: a *required* argument left unsupplied was already
        # reported above, and an optional one with no default has nothing to ground.
        declared_source = validator.get_function_argument_default_source(f_type.clean_name, argument)
        assert declared_source is not MISSING  # unsupplied arguments must be default; verified before this _ground call
        declared_default = validator.get_parsed_function_argument_default(f_type.clean_name, argument)
        declared_type, _, _ = validator.get_function_argument_interface(f_type.clean_name, argument)
        # Two *independent* things can still be waiting on the application, and they are settled
        # differently -- which is why this is two questions rather than one condition:
        #
        #   1. the default's own contents, which takes *both* of the two properties that describe an
        #      expression, because neither implies the other. `is_fully_parsed` asks whether every part was
        #      built at all -- a custom-type leaf with no expression was not -- and
        #      `is_value_template_dependent` asks whether any part is still waiting on a template argument.
        #      A `FunctionEvaluation` of `Add<T>` whose arguments all parsed is fully parsed *and* template
        #      dependent (measured: 24 of them); a value holding an unresolved default is the other way
        #      round. Only an expression that is both can never be reparsed into a different tree.
        #   2. how the expression's type relates to the *site's* type. That was left open whenever the site
        #      mentioned a template variable, however decided the expression itself is -- an expression
        #      reports its own dependence, never its type's.
        contents_are_decided = (
            declared_default is not None
            and declared_default.is_fully_parsed
            and not declared_default.is_value_template_dependent
        )
        site_type_is_decided = isinstance(declared_type, InstantiatedType)
        if contents_are_decided and site_type_is_decided:
            # Nothing was left open, so the declaration already holds the whole verdict -- which is
            # therefore also the expression this site applies.
            applied[argument] = declared_default
            continue
        if contents_are_decided:
            # Only (2). One subtype check settles it; reparsing would rebuild an identical tree to ask it.
            failure = _recheck_decided_default(
                f_name,
                f_type,
                argument,
                declared_default,
                declared_type,
                f_substitution_mapping,
                f_template_context,
                validator,
                location_id,
                attempts,
            )
            if failure is not None:
                return failure, dependencies, applied
            # No entry is added to `dependencies`: the declaration's own scan of this default was complete
            # (a decided tree has no unreached parts), so the declared edges already say everything. The
            # expression itself is unchanged by the subtype check, so the declaration is what was applied.
            applied[argument] = declared_default
            continue
        # From here on, a reparsing of the argument is needed; because the default-expression is not decided (or parsed)
        cached: GroundedArgumentDefault | None = validator.get_grounded_function_default(f_type.full_name, argument)
        if cached is None:
            # then the default argument of that Function was not parsed yet! Schedule it for parsing!
            to_ground[argument] = declared_source
            if declared_default is None:
                declaration_unparsed.add(argument)
            continue
        if cached.in_progress:
            # this is what represents a (possibly-nested) dependency cycle
            reason = (
                f'the default of argument "{argument}" of {f_type} can never be applied: grounding it '
                f"requires grounding it again"
            )
            attempts.append(ExpressionAttempt(ExpressionKind.FUNCTION_EVALUATION, reason, tried_type=f_type))
            return IllFormedExpression(reason, tuple(attempts)), dependencies, applied
        # A cached failure is re-reported rather than passed over: the entry is the verdict for this
        # application, and a second call site reaching it is in exactly the position the first one was.
        assert cached.expression is not None  # equivalent to `not cached.in_progress`
        if not cached.expression.is_valid:
            return (
                _rejected_default(f_name, f_type, argument, cached.expression, attempts, location_id + [argument]),
                dependencies,
                applied,
            )
        dependencies[argument] = cached.sibling_dependencies
        applied[argument] = cached.expression
    # if there's nothing to parse, finish
    if not to_ground:
        return None, dependencies, applied

    # Every argument goes into scope, not just the unsupplied ones: a default may name a sibling the call
    # site *did* supply, and what it sees there is the argument's declared type, not the supplied value.
    argument_types: dict[str, TypeValue] = {}
    for argument in sorted(all_arguments):
        arg_location_id = location_id + [argument]
        argument_type, _, _ = validator.get_function_argument_interface(f_type.clean_name, argument)
        argument_type, _ = substitute(
            argument_type,
            f_substitution_mapping,
            f_template_context,
            expr_template_context,
            validator.get_type_template_instantiation_validator(),
            arg_location_id,
        )
        argument_types[argument] = argument_type

    assert f_template_context.name_of_type_defining_the_template_variables == f_type.clean_name, "{} - {}".format(
        f_template_context.name_of_type_defining_the_template_variables, f_type.clean_name
    )
    with validator.function_argument_scope(argument_types, f_template_context, append=False):
        for argument, declared_source in to_ground.items():
            argument_type = argument_types[argument]
            arg_location_id = location_id + [argument]
            _, argument_access, argument_provenance = validator.get_function_argument_interface(
                f_type.clean_name, argument
            )
            assert isinstance(argument_type, TYPE_VALUE_IS_INSTANCE_CHECK)
            # Published before the parse, not after, so that a default which reaches itself finds the
            # in-progress entry instead of recursing. (An exception escaping the parse leaves the marker
            # behind, which is harmless: it aborts the whole check.)
            validator.put_grounded_function_default(f_type.full_name, argument, GroundedArgumentDefault(None))
            grounded = parse_expression(
                declared_source,
                argument_type,
                argument_provenance,
                argument_access,
                # The default's text lives in the Function, so the Function's mapping -- *replacing* the
                # call site's, not merged with it -- is what grounds it. The context passed alongside is
                # the Function's for the same reason, though while `key_type` is ground nothing can tell
                # the two apart: a ground application makes `f_substitution_mapping` ground, so every
                # substitution below lands in the empty context either way.
                validator,
                arg_location_id,
                template_substitution=f_substitution_mapping,
                confidence_place=ConfidencePlace.VALUE,
                # Counted like an instantiation default, and for the same reason: each level here is a
                # *new application*, because a level that repeated one is the in-progress case above. So a
                # default that keeps growing its own application -- `F<T>`'s argument defaulting to
                # `F<Box<T>>` -- never repeats and is stopped only by the limit.
                expansion_depth=expansion_depth + 1,
            )
            grounded_dependencies = frozenset(
                subexpression.value.variable_name
                for subexpression in grounded.all_subexpressions(Variable)
                if isinstance(subexpression.value, Variable) and subexpression.value.variable_name in all_arguments
            )
            validator.put_grounded_function_default(
                f_type.full_name, argument, GroundedArgumentDefault(grounded, grounded_dependencies)
            )
            _offer_grounding_as_the_declarations_parse(
                f_type, argument, grounded, f_template_context, declaration_unparsed, validator
            )
            if not grounded.is_valid:
                return (
                    _rejected_default(f_name, f_type, argument, grounded, attempts, arg_location_id),
                    dependencies,
                    applied,
                )
            dependencies[argument] = grounded_dependencies
            applied[argument] = grounded
    return None, dependencies, applied


def _offer_grounding_as_the_declarations_parse(
    key_type: InstantiatedType,
    argument: str,
    grounded: Expression,
    f_template_context: TemplateContext,
    declaration_unparsed: set[str],
    validator: ExpressionParserValidator,
) -> None:
    """
    Hand a grounding back to the declaration, when the two parses cannot differ.

    Grounding reaches a default the declaration has not parsed yet in exactly one window: `init_expressions`
    fills the Functions' parsed defaults one at a time, and parsing one Function's default can evaluate a
    Function later in that loop (§7). The default is then parsed here -- and parsed *again*, from the same
    source, when the loop reaches its Function. Sometimes those two parses cannot come out differently, and
    then the second one is pure waste; this is where that is noticed.

    They cannot differ when **the declaring Function has no template variables**. Everything grounding does
    over and above the declaration's parse is substitution, and with no variables to substitute every one of
    them is the identity: the argument type is the declared type, the sibling types put back in scope are
    the declared ones, the Function's template context is the declaration's, and the mapping is empty. What
    is left is the same source parsed against the same type in the same scope.

    That leaves two differences, and neither can change the tree:

    * ``parse_template_expressions_without_type_checks`` is set at the declaration and not here. It decides
      one thing only -- whether a *non-ground* site is walked into or cut off with a placeholder -- so it
      can only matter where something is template dependent, and such a parse is refused below.
    * The enclosing concept's template context and identifier are still the current ones here, so a bare
      name that happens to be an *enclosing* Function's template variable is read as one, which the
      declaration's pass would not do. It cannot slip through: with this Function's mapping empty that
      variable is not substituted either, so the expression is template dependent, and is refused below.

    Hence the conditions: the expression must be valid, fully parsed and template independent -- the same
    pair of questions the decided-default shortcut asks, for the same reason (`Expression.is_fully_parsed`).
    Anything less is an expression the declaration's parse could still build differently, and it is dropped.

    What the declaration's pass does with the parse -- record the sibling edges it names, store it on the
    Function -- it still does; only the reparse is skipped.
    """
    if argument not in declaration_unparsed or f_template_context.variables:
        return
    if not grounded.is_valid or not grounded.is_fully_parsed or grounded.is_value_template_dependent:
        return
    validator.put_parsed_function_argument_default(key_type.clean_name, argument, grounded)


def _recheck_decided_default(
    key: str,
    key_type: InstantiatedType,
    argument: str,
    declared_default: Expression,
    declared_type: TypeValue,
    f_substitution_mapping: dict[str, ConceptHierarchyTemplateArgument],
    f_template_context: TemplateContext,
    validator: ExpressionParserValidator,
    location_id: LocationId,
    attempts: list[ExpressionAttempt],
) -> IllFormedExpression | None:
    """
    Settle a default that is decided everywhere except in its relation to the site's type.

    An expression reports its *own* template dependence, never its type's, so
    ``{"Mk<Integer>": {"v": 1}}`` at an argument declared `Cell<T>` is fully decided -- a ground evaluation
    with ground arguments -- while the one thing nobody could check yet is whether `Cell<Integer>` is a
    `Cell<T>`. Under `W<String>` it is not.

    So the application decides one question here, and it is answered with one subtype check. Reparsing would
    rebuild an identical tree to ask it.

    **This is narrower than a reparse, and one open defect is what keeps it sound.** A reparse would
    revalidate an `Inst` value against the *substituted* schema, and this does not. That is safe only
    because a value whose schema substitution could change it has a custom-type leaf that depends on
    templates, which makes the expression template dependent and sends it down the reparse path instead --
    with one exception: `substitute_schema` does not substitute `min_items_def` / `minimum_def` / ... (see
    the defect table in ``EXPRESSIONS_AND_INSTANTIATION_SCHEMAS.md``), so a schema whose only
    template-dependence sits in one of *those* keywords is not enforced either way today. If that defect is
    fixed, this shortcut has to be revisited: such a value would be decided, would come through here, and
    would never meet the substituted keyword.
    """
    expr_template_context = validator.get_current_template_context()

    def ground(type_value: TypeValue) -> TypeValue:
        substituted, _ = substitute(
            type_value,
            f_substitution_mapping,
            f_template_context,
            expr_template_context,
            validator.get_type_template_instantiation_validator(),
            location_id,
        )
        return substituted

    argument_type = ground(declared_type)
    value_type = declared_default.value.value_type
    assert value_type is not None, f"a valid expression has a type; {declared_default.unparsed} has none"
    # The expression's own type may mention the Function's variables too -- an `Inst` of `Cell<T>` is typed
    # `Cell<T>` -- so it is grounded by the same mapping before the two are compared.
    # Both sides are grounded before they are compared so the answer is definite. `_check_if_subtype` reads
    # existentially -- with a template variable left in, "no instantiation could make this hold" is the only
    # thing it can report `False` for, and a call site needs "this does not hold". No test distinguishes it,
    # because the expressions that reach here are typed by the declared type itself and so compare equal
    # either way; it is two lines, and it removes the need to rely on that.
    if value_type.depends_on_templates:
        value_type = ground(value_type)
    if _check_if_subtype(validator, value_type, argument_type, expr_template_context, location_id):
        return None
    reason = (
        f'the default {declared_default.unparsed} of {key} argument "{argument}" has type {value_type}, '
        f"which is not a subtype of {argument_type} under this application"
    )
    attempts.append(
        ExpressionAttempt(
            ExpressionKind.FUNCTION_EVALUATION,
            f'the default of the unsupplied argument "{argument}" does not hold for {key_type}',
            tried_type=key_type,
        )
    )
    return IllFormedExpression(reason, tuple(attempts))


def _rejected_default(
    key: str,
    key_type: InstantiatedType,
    argument: str,
    grounded: Expression,
    attempts: list[ExpressionAttempt],
    argument_location_id: LocationId,
) -> IllFormedExpression:
    """Report one default that does not hold for this application, keeping the parse's own explanation."""
    assert isinstance(grounded.value, IllFormedExpression)
    reason = (
        f'the default {grounded.unparsed} of {key} argument "{argument}" is not a valid '
        f"{grounded.required_expression_type} expression under this application: {grounded.value.reason}"
    )
    attempts.append(
        ExpressionAttempt(
            ExpressionKind.FUNCTION_EVALUATION,
            f'the default of the unsupplied argument "{argument}" does not hold for {key_type}',
            tried_type=key_type,
            cause=grounded.value,
            cause_location_id=argument_location_id,
        )
    )
    return IllFormedExpression(reason, tuple(attempts))


def _check_function_return(
    f_type: TypeValue,
    expr_type: TypeValue,
    validator: ExpressionParserValidator,
    f_template_context: TemplateContext,
    template_substitution: dict[str, ConceptHierarchyTemplateArgument],
    location_id: LocationId,
) -> tuple[TypeValue | None, bool | None, bool | None, bool] | IllFormedExpression:
    expr_template_context = validator.get_current_template_context()
    function_return = validator.get_function_return_interface(f_type.clean_name)
    if function_return is None and expr_type is not None:
        reason = f"Function {f_type.full_name} does not return anything; expected a return type of {expr_type}!"
        return IllFormedExpression(
            reason, (ExpressionAttempt(ExpressionKind.FUNCTION_EVALUATION, reason, tried_type=f_type),)
        )
    if function_return is None:
        return None, None, None, True

    is_result_modifiable = function_return[1] != FunctionResultAccessor.GET
    is_result_addressable = function_return[2] == ValueDomainArgumentProvenance.ADDR

    # substitute `function_return_type` with template instantiation of Function
    function_return_type, _ = substitute(
        function_return[0],
        template_substitution,
        # `function_return_type` is written in the *Function's* context and `f_substitution_mapping`
        # maps the Function's variables to values written in the enclosing one -- so the Function's
        # context is `template_context_of_value`, not the other way round. Swapping them only shows
        # when the two use different variable names, because the guard in `substitute` compares
        # names against the mapping's keys.
        f_template_context,
        expr_template_context,
        validator.get_type_template_instantiation_validator(),
        location_id,
    )
    assert isinstance(function_return_type, TYPE_VALUE_IS_INSTANCE_CHECK)
    check_passed = (
        expr_type is None
        or isinstance(expr_type, TemplateVariable)
        or _check_if_subtype(validator, function_return_type, expr_type, expr_template_context, location_id)
    )
    return function_return_type, is_result_modifiable, is_result_addressable, check_passed


def parse_function_evaluation_expression(
    key: str,
    value: object,
    expr_type: TypeValue | None,
    validator: ExpressionParserValidator,
    location_id: LocationId,
    recursively_parse: bool,
    parse_template_expressions_without_type_checks: bool,
    force_function_evaluation_interpretation: bool | None,
    ensure_expression_invariant: Callable[[list[ExpressionValue], TypeValue], bool | None],
    attempts: list[ExpressionAttempt],
    template_substitution: dict[str, ConceptHierarchyTemplateArgument] | None = None,
    expansion_depth: int = 0,
) -> tuple[list[ExpressionValue], TypeValue | None, bool, FunctionInterpretation]:
    """
    Returns ``(expressions, key_type, is_function_subtype, interpretation)``.

    ``interpretation`` is what this site decided about ``{key: value}``,
    for the instantiation schema below to honor; see :class:`FunctionInterpretation`.
    """
    expr_template_context = validator.get_current_template_context()
    expressions_res = []

    f_location_id = location_id + [key]
    function_composition_type = validator.create_instantiated_type("FunctionComposition", f_location_id)
    function_type = validator.create_instantiated_type("Function", f_location_id)

    # An interpretation marker is part of the key, not part of the name it carries:
    # the type is resolved from the remainder, while `f_location_id` keeps the marked key,
    # because that is what the author wrote and what a diagnosis should point at.
    marker, key_without_marker = split_function_interpretation_marker(key)
    try:
        key_type = validator.create_possibly_template_dependent_type(key_without_marker, f_location_id)
        if template_substitution:
            # The key is written in source text, so it can name the enclosing concept's template
            # variables (`{"Add<T>": ...}`); ground them before anything is decided from the type.
            key_type = substitute_template_variables_in_value(
                key_type,
                template_substitution,
                expr_template_context,
                TemplateContext("global"),
                validator.get_type_template_instantiation_validator(),
                f_location_id,
            )
    except CHSemanticError as e:
        if e.args[0] == f"ParsedType '{key}' is not a template variable (in this context) nor a concept!":
            # The single key is not a type at all, so neither an FEval nor a Narrow was ever possible.
            reason = f'"{key}" is not a concept or a template variable of this Concept Hierarchy'
            attempts.append(ExpressionAttempt(ExpressionKind.FUNCTION_EVALUATION, reason))
            attempts.append(ExpressionAttempt(ExpressionKind.NARROW, reason))
            return expressions_res, None, False, FunctionInterpretation.UNSPECIFIED
        raise e
    if not isinstance(key_type, TemplateVariable) and not validator.is_a_subtype_of_b(
        key_type, validator.create_instantiated_type("ValueDomain", f_location_id), f_location_id
    ):
        reason = (
            f"{key_type} is not a ValueDomain Type. It seems to be a DomainConcept. "
            f"Only a ValueDomain Type can be used in an expression value!"
        )
        attempts.append(ExpressionAttempt(ExpressionKind.FUNCTION_EVALUATION, reason, tried_type=key_type))
        attempts.append(ExpressionAttempt(ExpressionKind.NARROW, reason, tried_type=key_type))
        expressions_res.append(IllFormedExpression(reason, tuple(attempts)))
        # `is_function_subtype` is not decided yet and is not consulted => return False (at that position)
        return expressions_res, None, False, FunctionInterpretation.UNSPECIFIED
    elif not isinstance(key_type, TemplateVariable) and validator.is_type_abstract(key_type):
        reason = f"{key_type} is an abstract type, so it can not be used in an expression value"
        attempts.append(ExpressionAttempt(ExpressionKind.FUNCTION_EVALUATION, reason, tried_type=key_type))
        attempts.append(ExpressionAttempt(ExpressionKind.NARROW, reason, tried_type=key_type))
        expressions_res.append(IllFormedExpression(reason, tuple(attempts)))
        # `is_function_subtype` is not decided yet and is not consulted => return False (at that position)
        return expressions_res, key_type, False, FunctionInterpretation.UNSPECIFIED

    # decide whether to proceed with the FEval expression checking based on `force_function_evaluation_interpretation`
    """
    **force_function_evaluation_interpretation**: None, True, False

    **expr_type**: None, template-variable, possible FunctionComposition, not FunctionComposition
        None: this comes from a FunctionComposition instantiation
        possible FunctionComposition: i.e. either FunctionComposition or a template-dependent version
                                      FunctionCompositionRes<T>, which is a FunctionComposition

    do the FEval expression analysis?
        if expr_type is None and force_function_evaluation_interpretation is not None:
            impossible case! RuntimeError!
        if force_function_evaluation_interpretation is None:
            don't do if expr_type is a possible FunctionComposition
        if force_function_evaluation_interpretation is False:
            don't do
        if force_function_evaluation_interpretation is True:
            don't do if expr_type is a possible FunctionComposition

    False x template-variable: no (this is explicitly set to not FEval)
    False x possible FunctionComposition: no (this will be checked again when force_function_evaluation_interpretation
                                              is None and expr_type is None from the instantiation schema)
    """
    if expr_type is None and force_function_evaluation_interpretation is not None:
        raise RuntimeError(
            f"Impossible case: expr_type: {expr_type}, force FEval: {force_function_evaluation_interpretation}"
        )
    is_function_subtype = _check_if_subtype(validator, key_type, function_type, expr_template_context, f_location_id)
    possible_function_composition = (
        expr_type is not None
        and not isinstance(expr_type, TemplateVariable)
        and _check_if_subtype(validator, expr_type, function_composition_type, expr_template_context, f_location_id)
    )
    # A marker qualifies a key that names a Function and nothing else: there is no interpretation to
    # assert about a type that cannot be called, composed or instantiated as one. A template variable is exempt: nothing
    # about `T` says it is a Function, and the marker is written there precisely because the author cannot
    # annotate the substituted form (see `TestAnInterpretationOnATemplateVariableKeySurvivesSubstitution`).
    if marker is not None and not isinstance(key_type, TemplateVariable) and not is_function_subtype:
        reason = (
            f'the "{key.split(":", 1)[0]}:" marker only qualifies a key that names a Function, '
            f"and {key_type} is not a Function"
        )
        attempts.append(ExpressionAttempt(ExpressionKind.FUNCTION_EVALUATION, reason, tried_type=key_type))
        expressions_res.append(IllFormedExpression(reason, tuple(attempts)))
        return expressions_res, key_type, is_function_subtype, FunctionInterpretation.UNSPECIFIED

    # What this site decides about the object, for the schema below to honor (`[CH].md` 10.2).
    # A marker is explicit and beats every default; the keyword is the older, two-valued way of saying
    # part of the same thing, and `NOT_AN_EVALUATION` is what it says when it says `false`.
    if marker is not None:
        interpretation = marker
    elif force_function_evaluation_interpretation is False:
        interpretation = FunctionInterpretation.NOT_AN_EVALUATION
    elif force_function_evaluation_interpretation:
        interpretation = FunctionInterpretation.EVALUATION
    elif possible_function_composition:
        interpretation = FunctionInterpretation.NOT_AN_EVALUATION
    else:
        interpretation = FunctionInterpretation.UNSPECIFIED

    # A `FunctionComposition` value is recognized by its instantiation schema and never by this function:
    # no Function returns a `FunctionComposition`, so `res(K) <= tau` could not hold anyway, and asking it
    # here is what used to reject `{"LessEqual<Number>": ...}` at a `FunctionCompositionRes<Boolean>` site
    # with "Boolean is not a subtype of FunctionCompositionRes<Boolean>".
    # Only the `"properties": "args"` node evaluates a composed Function, and it calls in with no expected type at all.
    evaluate_here = (
        is_function_subtype
        and not possible_function_composition
        and interpretation in (FunctionInterpretation.UNSPECIFIED, FunctionInterpretation.EVALUATION)
    )
    if not evaluate_here:
        return expressions_res, key_type, is_function_subtype, interpretation

    # wrong value kind; expected a JSON object in which the Function's arguments are defined
    if not isinstance(value, dict):
        reason = f"Wrong value type; expected a JSON object in which the Function's arguments are defined, not {value}!"
        attempts.append(ExpressionAttempt(ExpressionKind.FUNCTION_EVALUATION, reason, tried_type=key_type))
        expressions_res.append(IllFormedExpression(reason, tuple(attempts)))
        return expressions_res, key_type, True, FunctionInterpretation.UNSPECIFIED

    # A key that is a bare template variable -- `{"T": {...}}` -- names no concept, so almost nothing about
    # the evaluation can be decided: not which Function this is, not its interface, not whether its `res`
    # fits the site. `_check_if_subtype(T, Function)` answers MAYBE and `SubtypeCheckResult.__bool__`
    # treats only a definite NO as falsy, so control reaches here with `is_function_subtype` truthy -- and
    # everything below needs a concept name (`get_template_context(key_type.clean_name)` asserted).
    #
    # The one thing that *is* decidable is the shape checked just above: a Function evaluation's value is
    # an object of arguments, whatever the Function turns out to be. That much having held, the expression
    # is recorded as *possible* and left for the grounded reparse, where `T` is substituted and the key
    # names a real type. `PossibleFunctionEvaluationExpression` is template dependent and not fully
    # parsed, which is exactly what "decide this later" means to `_ground_unsupplied_argument_defaults`.
    if isinstance(key_type, TemplateVariable):
        expressions_res.append(PossibleFunctionEvaluationExpression())
        return expressions_res, key_type, True, FunctionInterpretation.UNSPECIFIED

    # create substitution mapping
    f_concept_name = key_type.clean_name
    f_substitution_mapping: dict[str, ConceptHierarchyTemplateArgument] = {}
    f_template_context: TemplateContext = validator.get_template_context(f_concept_name)
    for t_arg_name, t_arg_val in zip(f_template_context.variables, key_type.template_arguments):
        f_substitution_mapping[t_arg_name] = t_arg_val

    # check function result type (if any)
    res_of_check_return = _check_function_return(
        key_type, expr_type, validator, f_template_context, f_substitution_mapping, f_location_id
    )
    if isinstance(res_of_check_return, IllFormedExpression):
        expressions_res.append(res_of_check_return)
        return expressions_res, key_type, True, interpretation

    function_return_type, is_result_modifiable, is_result_addressable, function_subtype_check = res_of_check_return
    if not function_subtype_check:
        reason = f"Function result type {function_return_type} is not a subtype of {expr_type}"
        attempts.append(ExpressionAttempt(ExpressionKind.FUNCTION_EVALUATION, reason, tried_type=key_type))
        expressions_res.append(IllFormedExpression(reason, tuple(attempts)))
        return expressions_res, key_type, True, interpretation

    # check function arguments
    f_args: dict[str, Expression] = {}
    applied_defaults: dict[str, Expression] = {}
    if recursively_parse:
        # verify sub-expressions + make sure that the Function arguments are actually correct ones
        all_arguments = validator.get_function_arguments(f_concept_name)
        sub_scope_vars = validator.get_function_variables_to_add_per_argument(f_concept_name)
        for f_arg_name, f_arg_expr_val in value.items():
            if not validator.is_function_argument(f_concept_name, f_arg_name):
                reason = f'Function {key} does not define the argument "{f_arg_name}"; only {sorted(all_arguments)}'
                attempts.append(ExpressionAttempt(ExpressionKind.FUNCTION_EVALUATION, reason, tried_type=key_type))
                expressions_res.append(IllFormedExpression(reason, tuple(attempts)))
                return expressions_res, key_type, True, FunctionInterpretation.UNSPECIFIED
            f_arg_type, f_arg_access, f_arg_prov = validator.get_function_argument_interface(f_concept_name, f_arg_name)
            # substitute `f_arg_type` with template instantiation of Function
            arg_location_id = f_location_id + [f_arg_name]
            f_arg_type, _ = substitute(
                f_arg_type,
                f_substitution_mapping,
                f_template_context,
                expr_template_context,
                validator.get_type_template_instantiation_validator(),
                arg_location_id,
            )
            assert isinstance(f_arg_type, TYPE_VALUE_IS_INSTANCE_CHECK)
            f_arg_sub_scope_vars: dict[str, TypeValue] = {}
            for f_arg_sub_scope_var_name, f_arg_sub_scope_var_type in sub_scope_vars.get(f_arg_name, {}).items():
                sub_scope_var_location_id = f_location_id + [
                    FunctionDefinition.function_sub_scopes,
                    f_arg_name,
                    f_arg_sub_scope_var_name,
                ]
                subst_f_arg_sub_scope_var_type, _ = substitute(
                    f_arg_sub_scope_var_type[0],
                    f_substitution_mapping,
                    f_template_context,
                    expr_template_context,
                    validator.get_type_template_instantiation_validator(),
                    sub_scope_var_location_id,
                )
                if f_arg_sub_scope_var_type[1]:
                    assert f_arg_sub_scope_var_name in f_args or f_arg_sub_scope_var_name in applied_defaults
                    var_value = f_args.get(
                        f_arg_sub_scope_var_name, applied_defaults.get(f_arg_sub_scope_var_name, None)
                    )
                    assert var_value is not None and isinstance(var_value, Expression)
                    if not isinstance(var_value.value, InstExpression) or not isinstance(var_value.unparsed, str):
                        raise NotImplementedError(
                            "Did not implement setting a dynamic variable name in argument subscope..."
                        )
                    if isinstance(var_value.value, DefaultSerializationExpression):
                        f_arg_sub_scope_var_name = var_value.unparsed
                    else:
                        f_arg_sub_scope_var_name = var_value.unparsed[2:]  # strip the "s:" prefix
                f_arg_sub_scope_vars[f_arg_sub_scope_var_name] = subst_f_arg_sub_scope_var_type
            with validator.function_argument_scope(f_arg_sub_scope_vars, None, append=True):
                arg_expr = parse_expression(
                    f_arg_expr_val,
                    f_arg_type,
                    f_arg_prov,
                    f_arg_access,
                    validator,
                    arg_location_id,
                    parse_template_expressions_without_type_checks,
                    template_substitution,
                    expansion_depth,
                    confidence_place=ConfidencePlace.VALUE,
                )
            if not arg_expr.is_valid:
                assert isinstance(arg_expr.value, IllFormedExpression)
                reason = f"{key} argument {f_arg_name}'s value {f_arg_expr_val} is invalid:\n{arg_expr.value.reason}"
                attempts.append(
                    ExpressionAttempt(
                        ExpressionKind.FUNCTION_EVALUATION,
                        f'argument "{f_arg_name}" is not a valid {f_arg_type} expression',
                        tried_type=key_type,
                        cause=arg_expr.value,
                        cause_location_id=arg_location_id,
                    )
                )
                expressions_res.append(IllFormedExpression(reason, tuple(attempts)))
                return expressions_res, key_type, True, FunctionInterpretation.UNSPECIFIED
            f_args[f_arg_name] = arg_expr
        # verify required arguments are present
        required_arguments: set[str] = validator.get_required_function_arguments(f_concept_name)
        missing_arguments: set[str] = set(
            required_arg for required_arg in required_arguments if required_arg not in f_args
        )
        if missing_arguments:
            reason = (
                f"Argument(s) {sorted(missing_arguments)} are missing from the Function evaluation interface of {key}!"
            )
            attempts.append(ExpressionAttempt(ExpressionKind.FUNCTION_EVALUATION, reason, tried_type=key_type))
            expressions_res.append(IllFormedExpression(reason, tuple(attempts)))
            return expressions_res, key_type, True, FunctionInterpretation.UNSPECIFIED
        # verify that the dependencies between the remaining default arguments are not cyclic
        supplied_arguments = set(f_args)
        unsupplied_arguments: set[str] = all_arguments - supplied_arguments
        default_argument_dependencies = validator.get_default_argument_dependencies(f_concept_name)
        # Ground first, then check the graph. Once the application is ground, each unsupplied
        # default has to be a valid expression *for it* -- and grounding is also the only place the
        # complete dependency set exists, because the definition-time scan stops wherever the type
        # stopped being decidable. Only `InstantiatedType` is ground; a call site still inside a
        # template gets its turn when the enclosing schema is built for an application (stage 1).
        if isinstance(key_type, InstantiatedType):
            grounding_res = _ground_unsupplied_argument_defaults_in_instantiated_context(
                key,
                key_type,
                all_arguments,
                unsupplied_arguments,
                f_substitution_mapping,
                f_template_context,
                validator,
                f_location_id,
                attempts,
                expansion_depth,
            )
            default_failure, grounded_dependencies, applied_defaults = grounding_res
            if default_failure is not None:
                expressions_res.append(default_failure)
                if ensure_expression_invariant(expressions_res, expr_type):
                    return expressions_res, key_type, True, FunctionInterpretation.UNSPECIFIED
            elif default_argument_dependencies is not None and grounded_dependencies:
                # Union rather than replacement. Grounding sees strictly more than the
                # definition-time scan did -- the only way it could see *less* is if substitution
                # turned a sibling reference into something else, which needs an argument and a
                # template variable of the same name, and those cannot collide (arguments start
                # lowercase, template variables uppercase). So the two agree today and no test can
                # tell the union from a replacement; it is kept because losing an edge is the
                # failure that matters, and the union cannot lose one if that ever changes.
                merged = dict(default_argument_dependencies)
                for argument, argument_dependencies in grounded_dependencies.items():  # type: str, frozenset[str]
                    merged[argument] = merged.get(argument, frozenset()) | argument_dependencies
                default_argument_dependencies = frozendict(merged)
        if default_argument_dependencies is not None and not _validate_acyclic_default_argument_dependencies(
            default_argument_dependencies, supplied_arguments
        ):
            reason = (
                f"The dependency graph between the remaining default arguments {sorted(unsupplied_arguments)} of "
                f"the Function evaluation of {key} is not acyclic!"
            )
            attempts.append(ExpressionAttempt(ExpressionKind.FUNCTION_EVALUATION, reason, tried_type=key_type))
            expressions_res.append(IllFormedExpression(reason, tuple(attempts)))
            return expressions_res, key_type, True, FunctionInterpretation.UNSPECIFIED

    f_eval = FunctionEvaluation(
        key_type,
        function_return_type,
        f_args,
        is_result_addressable,
        is_result_modifiable,
        function_return_type != expr_type,
        applied_defaults,
    )

    was_error = False
    if recursively_parse:
        # add variables in existing scope
        vars_to_add_in_existing_scope: dict[str, tuple[TypeValue, str]] = {}
        for var_name, var_type in validator.get_function_variables_to_add_in_existing_scope(f_concept_name).items():
            var_location_id = f_location_id + [
                FunctionDefinition.function_add_new_variables_in_existing_scope,
                var_name,
            ]
            subst_var_type, _ = substitute(
                var_type[0],
                f_substitution_mapping,
                f_template_context,
                expr_template_context,
                validator.get_type_template_instantiation_validator(),
                var_location_id,
            )
            orig_var_name = var_name
            if var_type[1]:
                assert var_name in f_args or var_name in applied_defaults
                var_value = f_args.get(var_name, applied_defaults.get(var_name, None))
                assert var_value is not None and isinstance(var_value, Expression)
                if not isinstance(var_value.value, InstExpression) or not isinstance(var_value.unparsed, str):
                    raise NotImplementedError("Did not implement setting a dynamic variable name...")
                if isinstance(var_value.value, DefaultSerializationExpression):
                    var_name = var_value.unparsed
                else:
                    var_name = var_value.unparsed[2:]  # strip the "s:" prefix
            vars_to_add_in_existing_scope[var_name] = (subst_var_type, orig_var_name)
        try:
            validator.add_variables_in_existing_scope(vars_to_add_in_existing_scope)
        except RuntimeError as e:
            if " already contains these variables: " not in e.args[0]:
                raise
            duplicate_variables = e.args[1]
            duplicate_variable_provenance = e.args[2]
            reason = f"VariableContext already contains these variables: {duplicate_variables}. Can't add again!"
            errors = tuple(
                CHSemanticError(
                    f"VariableContext already contains the variable {duplicate_var_name!r}",
                    location_id=f_location_id
                    + [FunctionDefinition.function_add_new_variables_in_existing_scope, provenance],
                )
                for duplicate_var_name, provenance in zip(duplicate_variables, duplicate_variable_provenance)
            )
            attempts.append(
                ExpressionAttempt(ExpressionKind.FUNCTION_EVALUATION, reason, tried_type=key_type, schema_errors=errors)
            )
            expressions_res.append(IllFormedExpression(reason, tuple(attempts)))
            was_error = True

    if not was_error:
        expressions_res.append(f_eval)
    return expressions_res, key_type, True, interpretation


def _parse_expression_of_json_object(
    key: str,
    value: object,
    expr_type: TypeValue,
    validator: ExpressionParserValidator,
    location_id: LocationId,
    recursively_parse: bool,
    parse_template_expressions_without_type_checks: bool,
    function_interpretation_from_caller: FunctionInterpretation,
    ensure_expression_invariant: Callable[[list[ExpressionValue], TypeValue], bool | None],
    attempts: list[ExpressionAttempt],
    template_substitution: dict[str, ConceptHierarchyTemplateArgument] | None = None,
    expansion_depth: int = 0,
) -> tuple[list[ExpressionValue], FunctionInterpretation]:
    """Returns ``(expressions, function_interpretation)``."""
    expr_template_context = validator.get_current_template_context()
    # An interpretation handed down by an enclosing site is expressed as the older tri-state the FEval
    # parser takes, and only here, where nothing else reads it. A marker written on *this* key is read
    # there rather than passed in, because the key has to be split before it can be resolved as a type.
    if function_interpretation_from_caller is FunctionInterpretation.NOT_AN_EVALUATION:
        force_function_evaluation_interpretation = False
    elif function_interpretation_from_caller is FunctionInterpretation.EVALUATION:
        force_function_evaluation_interpretation = True
    else:
        force_function_evaluation_interpretation = None
    expressions_res, key_type, is_function_subtype, intended_interpretation = parse_function_evaluation_expression(
        key,
        value,
        expr_type,
        validator,
        location_id,
        recursively_parse,
        parse_template_expressions_without_type_checks,
        force_function_evaluation_interpretation,
        ensure_expression_invariant,
        attempts,
        template_substitution,
        expansion_depth,
    )
    if key_type is None or ensure_expression_invariant(expressions_res, expr_type):
        return expressions_res, intended_interpretation

    # If the interpretation is COMPOSITION or EVALUATION, this can not be a `Narrow` expression.
    # If the interpretation is UNSPECIFIED, INSTANTIATION, or NOT_AN_EVALUATION, this can be a `Narrow` expression.
    # Confusion may arise at a `FunctionCompositionRes<Function>` site, where the "T" instantiation schema branch is a
    # `Narrow` Function instantiation, but could also be the composition or evaluation of an argumentless Function.
    if intended_interpretation in {FunctionInterpretation.COMPOSITION, FunctionInterpretation.EVALUATION}:
        return expressions_res, intended_interpretation

    if _check_if_subtype(validator, key_type, expr_type, expr_template_context, location_id):
        if not recursively_parse:
            expressions_res.append(NarrowExpression(None, key_type, key_type != expr_type))
            if ensure_expression_invariant(expressions_res, expr_type):
                return expressions_res, intended_interpretation
        elif isinstance(key_type, TemplateVariable):
            # `T` names no concept, so there is no instantiation schema to check the value against and no
            # `is_type_abstract` to ask -- the schema is whatever `T` turns out to be. The interpretation is still
            # *possible*, though, so it is recorded as one rather than dropped: at a template-dependent
            # site every interpretation the value could still have is kept, and the grounded reparse decides.
            expressions_res.append(PossibleNarrowExpression(key_type))
            if ensure_expression_invariant(expressions_res, expr_type):
                return expressions_res, intended_interpretation
        else:
            # abstract Types do not have instantiation schemas
            narrow_location_id = location_id + [key]
            narrow_res = _check_instantiation_schema(
                value,
                key_type,
                validator,
                narrow_location_id,
                template_substitution,
                expansion_depth,
                # The marker described `{K: w}`, and deciding it is a `Narrow` to `K` is what it was for;
                # `w` is now just `K`'s instantiation and has no interpretation of its own.
                FunctionInterpretation.UNSPECIFIED,
            )
            if narrow_res.parsed is not None and narrow_res.parsed.is_valid():
                expressions_res.append(NarrowExpression(narrow_res.parsed, key_type, key_type != expr_type))
                if ensure_expression_invariant(expressions_res, expr_type):
                    return expressions_res, intended_interpretation
            attempts.append(_instantiation_attempt(ExpressionKind.NARROW, key_type, narrow_res))
    else:
        attempts.append(
            ExpressionAttempt(
                ExpressionKind.NARROW,
                f"{key_type} is not a subtype of {expr_type}",
                tried_type=key_type,
            )
        )

    # if expr_type is InstantiatedType, this expression is neither a `FEval` nor a `Narrow`
    return expressions_res, intended_interpretation


class SubtypeVerdict(Enum):
    """
    The outcome of a subtype check whose operands may be template-dependent.

    NO
        There is no instantiation of the template variables under which the check holds.
    MAYBE
        The check holds under some, but not necessarily all, instantiations. The accompanying
        ``TemplateContext`` records the constraint on the template variables under which it holds.
    YES
        The check holds under every instantiation permitted by the template context.
    """

    NO = 0
    MAYBE = 1
    YES = 2


@dataclass(frozen=True)
class SubtypeCheckResult:
    """
    The result of :func:`check_if_subtype`.

    ``template_context`` is only set for a ``MAYBE`` verdict; it holds the constraint on the template
    variables under which ``a`` is a subtype of ``b``, and is what a later instantiation-time check must
    re-verify. ``errors`` is only set for a ``NO`` verdict and explains why the check failed.
    """

    verdict: SubtypeVerdict
    template_context: TemplateContext | None = None
    errors: tuple[ConceptHierarchyError, ...] = ()

    def __bool__(self) -> bool:
        """Existential reading: only a definite ``NO`` is falsy; a ``MAYBE`` is a "not yet ruled out"."""
        return self.verdict is not SubtypeVerdict.NO


def _general_subtype_check(
    validator: ExpressionParserValidator,
    a: TypeValue,
    b: TypeValue,
    template_context: TemplateContext,
    location_id: LocationId,
) -> SubtypeCheckResult:
    """
    Check whether ``a`` is a subtype of ``b``, where either may be a template variable or a
    template-dependent type.

    All template variables occurring in ``a`` or ``b`` must be template parameters of the ValueDomain or
    Function that the expression lies in, i.e. they must be variables of ``template_context``; a reference
    to any other variable is an invalid type application and is reported as such.

    Template arguments are matched **invariantly**: ``Box<Integer>`` is not a subtype of ``Box<Number>``.

    :return: a :class:`SubtypeCheckResult`; a ``MAYBE`` carries the template-variable constraint under which
        the subtype relation holds, which the (still to be written) instantiation-time check must verify.
    """
    _verify_subtype_check_operands(validator, a, b)

    if isinstance(a, InstantiatedType) and isinstance(b, InstantiatedType):
        # Neither side depends on template variables, so the answer is definite.
        if validator.is_a_subtype_of_b(a, b, location_id):
            return SubtypeCheckResult(SubtypeVerdict.YES)
        return SubtypeCheckResult(SubtypeVerdict.NO)

    type_template_instantiation_validator = validator.get_type_template_instantiation_validator()
    if isinstance(b, TemplateVariable):
        return _check_if_subtype_of_template_variable(
            type_template_instantiation_validator, a, b, template_context, location_id
        )
    return _check_if_subtype_of_type_application(
        type_template_instantiation_validator, a, b, template_context, location_id
    )


def _verify_subtype_check_operands(validator: ExpressionParserValidator, a: TypeValue, b: TypeValue) -> None:
    """Neither operand of a subtype check may be a variadic or a literal template variable."""
    for type_value, role in ((a, "subtype"), (b, "supertype")):
        if not isinstance(type_value, TemplateVariable):
            continue
        if not isinstance(type_value, NonVariadicTemplateVariable):
            raise RuntimeError(
                f'It can not be that the type "{type_value}" to be checked as {role} is a variadic template variable!'
            )
        if validator.is_literal_template_variable(type_value.clean_name):
            raise RuntimeError(f'It can not be that a type "{type_value}" is a literal template variable!')


def _check_if_subtype_of_template_variable(
    validator: TypeTemplateInstantiationValidator,
    a: TypeValue,
    b: NonVariadicTemplateVariable,
    template_context: TemplateContext,
    location_id: LocationId,
) -> SubtypeCheckResult:
    """
    ``b`` is an uninstantiated template variable, so ``a`` is a subtype of it exactly when ``b`` is
    instantiated to ``a`` itself or to one of ``a``'s supertypes. That can not be decided while ``b`` is
    uninstantiated, so it is recorded as an additional constraint on ``b`` instead.
    """
    if a.full_name == b.full_name:
        # The very same template variable; whatever it is instantiated to, it is a subtype of itself.
        return SubtypeCheckResult(SubtypeVerdict.YES)
    # `ASCENDANTS_OF` always excludes the literal itself, so the reflexive case is added explicitly.
    supertype_or_equal = TemplateConstraintOr(
        location_id,
        (
            validator.create_type_constraint_from_value(a, location_id, HierarchyCheckType.SELF, template_context),
            validator.create_type_constraint_from_value(
                a, location_id, HierarchyCheckType.ASCENDANTS_OF, template_context
            ),
        ),
    )
    narrowed = TemplateContext(
        template_context.name_of_type_defining_the_template_variables,
        template_context.variables,
        template_context.variadic_variables,
        template_context.add_and_constraint_to(b.clean_name, supertype_or_equal, location_id),
    )
    if narrowed.is_empty_constraint:
        return SubtypeCheckResult(SubtypeVerdict.NO)
    return SubtypeCheckResult(SubtypeVerdict.MAYBE, narrowed)


def _check_if_subtype_of_type_application(
    validator: TypeTemplateInstantiationValidator,
    a: TypeValue,
    b: InstantiatedType | TemplateDependentType,
    template_context: TemplateContext,
    location_id: LocationId,
) -> SubtypeCheckResult:
    """
    ``b`` is a type application, so "being a subtype of ``b``" is expressible as the constraint formula
    "a descendant of ``b``, whose template arguments match ``b``'s exactly", and ``a`` can be validated
    against it. Where that validation meets a template variable -- on either side -- it does not decide the
    check but accumulates the constraint under which it would hold.
    """
    b_constraint = validator.create_type_constraint_from_value(
        b, location_id, HierarchyCheckType.DESCENDANTS_OF, template_context
    )
    determinator = TemplateContextDeterminator(template_context)
    errors = validate_template_argument_value_against_constraint(
        b_constraint, a, determinator, validator, {}, location_id, collect_all_errors=True
    )
    if errors:
        return SubtypeCheckResult(SubtypeVerdict.NO, errors=tuple(errors))
    if determinator.determined is None:
        # Nothing had to be constrained, so the check holds for every instantiation.
        return SubtypeCheckResult(SubtypeVerdict.YES)
    if determinator.determined.is_empty_constraint:
        return SubtypeCheckResult(SubtypeVerdict.NO)
    return SubtypeCheckResult(SubtypeVerdict.MAYBE, determinator.determined)


def _check_if_subtype(
    validator: ExpressionParserValidator,
    a: TypeValue,
    b: TypeValue,
    template_context: TemplateContext,
    location_id: LocationId,
) -> bool:
    """
    Whether ``a`` can be a subtype of ``b``, read existentially: ``False`` means that no instantiation of the
    template variables can make ``a`` a subtype of ``b``, and the expression is therefore ill-formed.

    Use :func:`_general_subtype_check` directly to also obtain the constraint that a ``MAYBE`` result depends on.
    """
    return bool(_general_subtype_check(validator, a, b, template_context, location_id))


def _validate_acyclic_default_argument_dependencies(
    default_argument_dependencies: frozendict[str, frozenset[str]], supplied_arguments: set[str]
) -> bool:
    # Default arguments whose value must actually be evaluated at this call site:
    # supplied defaults are terminal (their expressions are never evaluated) and
    # are therefore excluded from the dependency graph entirely.
    unsupplied_arguments = default_argument_dependencies.keys() - supplied_arguments
    if not unsupplied_arguments:
        return True

    # in_degree[node]: number of not-yet-resolved unresolved dependencies of `node`.
    # successors[node]: unresolved default arguments that depend on `node`
    # (i.e., the reverse adjacency list, needed to propagate resolution in Kahn's algorithm).
    in_degree: dict[str, int] = {}
    successors: dict[str, list[str]] = {node: [] for node in unsupplied_arguments}

    for node in unsupplied_arguments:
        # Restrict this node's declared dependencies to the relevant subgraph:
        # non-default arguments and already-supplied defaults are always resolved,
        # so they contribute no edge and are dropped here.
        deps = default_argument_dependencies[node] & unsupplied_arguments
        in_degree[node] = len(deps)
        for dep in deps:
            successors[dep].append(node)

    # Nodes with no unresolved dependencies can be evaluated immediately.
    queue = deque(node for node, degree in in_degree.items() if degree == 0)
    resolved_count = 0

    # Standard Kahn's algorithm: repeatedly resolve nodes with in-degree 0 and
    # decrement the in-degree of their dependents. A node stuck with in-degree > 0
    # forever (never enqueued) is part of, or depends on, a cycle.
    while queue:
        node = queue.popleft()
        resolved_count += 1
        for successor in successors[node]:
            in_degree[successor] -= 1
            if in_degree[successor] == 0:
                queue.append(successor)

    # Acyclic iff every unresolved node was eventually resolved.
    # A self-dependency (node depends on itself) leaves in_degree >= 1 permanently,
    # so it is correctly caught here without special-casing.
    return resolved_count == len(unsupplied_arguments)
