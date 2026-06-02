# gr_benchmark/pddl_parser.py
"""
Minimal STRIPS PDDL Parser
===========================
Replaces pyperplan for parsing the Pereira 2020 benchmark dataset.
Handles the full dataset format without pyperplan's typing restrictions.

Supports:
  - :strips + :typing (the only requirements used in the dataset)
  - Typed parameters: (?x - block ?y - block)
  - Typed objects: (D R A W - block)
  - Negative effects: (not (pred args...))
  - Conjunctions: (and ...)
  - Uppercase/lowercase mixed (normalised to lower)

Does NOT support:
  - Conditional effects, quantifiers, derived predicates (not in dataset)
"""

from __future__ import annotations
import re
from itertools import product
from collections import deque
from dataclasses import dataclass, field


# ─── S-expression tokeniser / parser ───────────────────────────────

def _tokenize(text: str) -> list[str]:
    text = re.sub(r';[^\n]*', '', text)          # strip comments
    return re.findall(r'[()]|[^\s()]+', text)


def _parse_sexpr(tokens: list[str], pos: int = 0) -> tuple:
    """Parse one S-expression starting at pos. Returns (value, new_pos)."""
    if pos >= len(tokens):
        return None, pos
    tok = tokens[pos]
    if tok != '(':
        return tok.lower(), pos + 1    # atom — normalise to lowercase
    pos += 1
    items = []
    while pos < len(tokens) and tokens[pos] != ')':
        item, pos = _parse_sexpr(tokens, pos)
        if item is not None:
            items.append(item)
    return items, pos + 1              # consume ')'


def parse_pddl(text: str):
    """Parse PDDL text into a nested list structure."""
    tokens = _tokenize(text)
    result, _ = _parse_sexpr(tokens)
    return result


# ─── Type hierarchy ────────────────────────────────────────────────

def _parse_typed_list(items: list) -> dict:
    """
    Parse 'a b c - parent d e - other' → {a:parent, b:parent, c:parent, d:other, e:other}
    Also handles untyped lists → {a:object, b:object, ...}
    """
    mapping = {}
    pending = []
    i = 0
    while i < len(items):
        tok = items[i] if isinstance(items[i], str) else str(items[i])
        if tok == '-':
            i += 1
            parent = (items[i] if isinstance(items[i], str) else str(items[i])).lower()
            for name in pending:
                mapping[name.lower()] = parent
            pending = []
        else:
            pending.append(tok)
        i += 1
    for name in pending:
        mapping[name.lower()] = 'object'
    return mapping


def _build_type_subtypes(type_hierarchy: dict) -> dict:
    """Invert hierarchy: parent → set of all descendants (incl. self)."""
    subtypes = {t: {t} for t in type_hierarchy}
    subtypes.setdefault('object', {'object'})
    changed = True
    while changed:
        changed = False
        for t, parent in type_hierarchy.items():
            before = len(subtypes.setdefault(parent, {parent}))
            subtypes[parent] |= subtypes.get(t, {t})
            if len(subtypes[parent]) != before:
                changed = True
    return subtypes


# ─── Domain parser ─────────────────────────────────────────────────

@dataclass
class ActionSchema:
    name:       str
    parameters: list[tuple[str, str]]   # [(param_name, type_name), ...]
    pre_pos:    list[tuple]              # positive preconditions
    eff_add:    list[tuple]              # add effects
    eff_del:    list[tuple]              # delete effects


def _parse_formula(expr, bound: dict) -> tuple[list, list]:
    """
    Parse a STRIPS formula (precondition or effect).
    Returns (positive_atoms, negative_atoms) where each atom is a tuple of strings.
    bound = {param_name: type} for variables
    """
    if not expr:
        return [], []
    if isinstance(expr, str):
        return [(expr,)], []
    head = expr[0]
    if head == 'and':
        pos, neg = [], []
        for sub in expr[1:]:
            p, n = _parse_formula(sub, bound)
            pos += p; neg += n
        return pos, neg
    if head == 'not':
        p, _ = _parse_formula(expr[1], bound)
        return [], p
    # Simple atom: (pred arg1 arg2 ...)
    return [tuple(str(x) for x in expr)], []


def parse_domain(text: str) -> dict:
    """Parse domain PDDL. Returns dict with types, predicates, actions."""
    dom   = parse_pddl(text)
    types = {}          # type → parent_type
    preds = []
    actions = []

    for item in dom:
        if not isinstance(item, list) or not item:
            continue
        key = str(item[0]).lower()

        if key == ':types':
            types = _parse_typed_list(item[1:])

        elif key == ':action':
            # Parse action schema
            name = str(item[1]).lower()
            params_raw = []
            pre_pos, pre_neg = [], []
            eff_add, eff_del = [], []

            i = 2
            while i < len(item):
                kw = str(item[i]).lower()
                if kw == ':parameters':
                    # Flatten typed param list
                    raw = item[i+1] if isinstance(item[i+1], list) else []
                    params_raw = raw
                    i += 2
                elif kw == ':precondition':
                    pre_pos, pre_neg = _parse_formula(item[i+1], {})
                    i += 2
                elif kw == ':effect':
                    eff_add, eff_del = _parse_formula(item[i+1], {})
                    i += 2
                else:
                    i += 1

            # Parse typed parameter list
            params = []
            j = 0
            plist = params_raw
            pending = []
            while j < len(plist):
                tok = str(plist[j])
                if tok == '-':
                    j += 1
                    ptype = str(plist[j]).lower()
                    for p in pending:
                        params.append((p.lstrip('?'), ptype))
                    pending = []
                else:
                    pending.append(tok)
                j += 1
            for p in pending:
                params.append((p.lstrip('?'), 'object'))

            actions.append(ActionSchema(name, params, pre_pos, eff_add, eff_del))

    return {'types': types, 'predicates': preds, 'actions': actions}


# ─── Problem parser ────────────────────────────────────────────────

def parse_problem(text: str) -> dict:
    """Parse problem PDDL. Returns dict with objects, init, goal."""
    prob    = parse_pddl(text)
    objects = {}      # obj_name → type
    init    = []
    goal    = []

    for item in prob:
        if not isinstance(item, list) or not item:
            continue
        key = str(item[0]).lower()

        if key == ':objects':
            objects = _parse_typed_list(item[1:])

        elif key == ':init':
            for fact in item[1:]:
                if isinstance(fact, list):
                    init.append(tuple(str(x).lower() for x in fact))
                elif isinstance(fact, str):
                    init.append((fact.lower(),))

        elif key == ':goal':
            goal_expr = item[1] if len(item) > 1 else []
            pos, _    = _parse_formula(goal_expr, {})
            goal      = pos

    return {'objects': objects, 'init': init, 'goal': goal}


# ─── Grounder ──────────────────────────────────────────────────────

@dataclass
class GroundOperator:
    name:    str
    pre:     frozenset     # positive preconditions (fact strings)
    add:     frozenset     # add effects
    delete:  frozenset     # delete effects

    def applicable(self, state: frozenset) -> bool:
        return self.pre <= state

    def apply(self, state: frozenset) -> frozenset:
        return (state | self.add) - self.delete


@dataclass
class GroundTask:
    initial_state: frozenset
    operators:     list[GroundOperator]
    facts:         frozenset


def _fact_str(atom: tuple) -> str:
    return '(' + ' '.join(atom) + ')'


def ground(domain: dict, problem: dict) -> GroundTask:
    """Ground a typed STRIPS domain+problem into a GroundTask."""
    type_hier   = domain['types']
    subtypes    = _build_type_subtypes(type_hier)

    # objects grouped by type (use sets to avoid duplicates)
    obj_by_type_set: dict[str, set[str]] = {}
    for obj, typ in problem['objects'].items():
        for t, subs in subtypes.items():
            if typ in subs:
                obj_by_type_set.setdefault(t, set()).add(obj)
        obj_by_type_set.setdefault(typ, set()).add(obj)
        obj_by_type_set.setdefault('object', set()).add(obj)
    # Convert to sorted lists for deterministic grounding
    obj_by_type: dict[str, list[str]] = {t: sorted(s) for t, s in obj_by_type_set.items()}

    operators = []
    for schema in domain['actions']:
        # Collect objects for each parameter
        param_objects = []
        for (pname, ptype) in schema.parameters:
            objs = obj_by_type.get(ptype, list(problem['objects'].keys()))
            param_objects.append(objs)

        if not param_objects:
            # No parameters — single ground instance
            param_objects = [['_']]
            schema.parameters = [('_', 'object')]

        # All combinations
        for combo in product(*param_objects):
            if len(set(combo)) < len(combo):
                continue   # skip repeated objects (same-object combos)
            bind = {pname: obj for (pname, _), obj in zip(schema.parameters, combo)}

            def substitute(atom: tuple) -> str:
                return _fact_str(tuple(
                    bind.get(a.lstrip('?'), a) for a in atom
                ))

            pre    = frozenset(substitute(a) for a in schema.pre_pos)
            add    = frozenset(substitute(a) for a in schema.eff_add)
            delete = frozenset(substitute(a) for a in schema.eff_del)
            name   = f"({schema.name} {' '.join(combo)})" if combo != ('_',) else f"({schema.name})"

            operators.append(GroundOperator(name, pre, add, delete))

    # Initial state
    init = frozenset(_fact_str(f) for f in problem['init'])

    # All facts = union of all preconditions and effects
    all_facts: set[str] = set(init)
    for op in operators:
        all_facts |= op.pre | op.add | op.delete

    return GroundTask(init, operators, frozenset(all_facts))