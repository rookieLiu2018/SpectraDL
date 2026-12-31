import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spectradl.choices import split_choice


class Expression:
    """Simulates the Expression struct to represent a logical expression tree."""
    NOT_A = 1
    NOT_B = 2
    OP_AND = 4
    EXPR_A = 8
    EXPR_B = 16

    def __init__(self):
        self.flags = 0
        self.propA = None
        self.propB = None
        self.exprA = None
        self.exprB = None

class Property:
    """Simulates the Property struct."""
    def __init__(self, name, value=False):
        self.name = name
        self.value = value

    def __repr__(self):
        return f"Property({self.name})"

class Choice:
    """Simulates the Choice struct."""
    IF_EXPR = 1
    ELSE_EXPR = 2

    def __init__(self, name):
        self.name = name
        self.flags = 0
        self.if_expr = None
        self.props = []
        self.if_props = []
        self.else_props = []
        self.single = None
        self.if_single = None
        self.else_single = None
    
    def __repr__(self):
        return f"Choice({self.name})"

class Category:
    """Simulates the Category struct."""
    def __init__(self, name):
        self.name = name
        self.choices = []

    def __repr__(self):
        return f"Category({self.name})"

# --- TSL Parser (simulating logic from input.c) ---

class TSLParser:
    """
    Parses TSL file content to build Category, Choice, and Expression objects.
    """
    def __init__(self, tsl_content: str):
        self.tsl_content = tsl_content
        self.categories = []
        self.properties = {}
        self.FALSE_PROP = Property("F", False)

    def _get_or_create_property(self, name: str, add_prop: bool = True) -> Property:
        """Gets or creates a property, simulating the parse_property function."""
        if name in self.properties:
            return self.properties[name]
        if add_prop:
            new_prop = Property(name)
            self.properties[name] = new_prop
            return new_prop
        raise ValueError(f"Validation Error: The property '{name}' is not defined.")

    def _find_closing_paren(self, text: str, start_pos: int) -> int:
        """Finds the position of the matching closing parenthesis, simulating the close_parens function."""
        stack = 0
        pos = start_pos
        while pos < len(text):
            char = text[pos]
            if char == '(':
                stack += 1
            elif char == ')':
                if stack == 0:
                    return pos
                stack -= 1
            pos += 1
        raise ValueError(f"Expression has an unmatched parenthesis: '{text}'")

    def _find_first_operator(self, pattern: str, text: str) -> int:
        """Finds the first operator not within parentheses, simulating the first_operator function."""
        pos = 0
        while pos < len(text):
            match_pos = text.find(pattern, pos)
            if match_pos == -1:
                return -1
            
            paren_pos = text.rfind('(', 0, match_pos)
            if paren_pos != -1:
                closing_paren_pos = self._find_closing_paren(text, paren_pos + 1)
                if match_pos < closing_paren_pos:
                    pos = closing_paren_pos + 1
                    continue
            return match_pos
        return -1
    
    def _parse_operand(self, root: Expression, operand_str: str, is_operand_A: bool):
        """Parses an operand (which could be a property or a sub-expression), simulating parse_operand."""
        operand_str = operand_str.strip()
        
        not_flag = Expression.NOT_A if is_operand_A else Expression.NOT_B
        expr_flag = Expression.EXPR_A if is_operand_A else Expression.EXPR_B

        is_not = False
        if operand_str.startswith('!'):
            is_not = True
            operand_str = operand_str[1:].lstrip()

        # Check if it's a sub-expression (enclosed in parentheses or contains operators)
        is_sub_expression = (operand_str.startswith('(') and operand_str.endswith(')')) or \
                            ("||" in operand_str or "&&" in operand_str)
        
        if is_sub_expression:
            root.flags |= expr_flag
            if operand_str.startswith('(') and operand_str.endswith(')'):
                 # Recursively parse the content within the parentheses
                 sub_expr_str = operand_str[1:-1]
            else:
                 sub_expr_str = operand_str
            sub_expr = self._parse_expression(sub_expr_str)
            
            if is_not:
                root.flags |= not_flag

            if is_operand_A:
                root.exprA = sub_expr
            else:
                root.exprB = sub_expr
        else:
            # This is a property
            if is_not:
                root.flags |= not_flag
            prop = self._get_or_create_property(operand_str, add_prop=False)
            if is_operand_A:
                root.propA = prop
            else:
                root.propB = prop


    def _parse_expression(self, expr_str: str) -> Expression:
        """Recursively parses an expression string to build an Expression tree, simulating parse_expr."""
        root = Expression()
        expr_str = expr_str.strip()

        or_pos = self._find_first_operator("||", expr_str)
        
        if or_pos != -1:
            root.flags &= ~Expression.OP_AND
            self._parse_operand(root, expr_str[:or_pos], is_operand_A=True)
            self._parse_operand(root, expr_str[or_pos+2:], is_operand_A=False)
        else:
            and_pos = self._find_first_operator("&&", expr_str)
            if and_pos != -1:
                root.flags |= Expression.OP_AND
                self._parse_operand(root, expr_str[:and_pos], is_operand_A=True)
                self._parse_operand(root, expr_str[and_pos+2:], is_operand_A=False)
            else:
                root.propB = self.FALSE_PROP
                self._parse_operand(root, expr_str, is_operand_A=True)
        
        return root

    def parse(self):
        """Main parsing function, simulating parse_file."""
        current_cat = None
        for lineno, raw in enumerate(self.tsl_content.splitlines(), 1):
            line = raw.partition("#")[0].strip()
            if not line:
                continue
            if line.casefold() in {"environments:", "parameters:"}:
                current_cat = None
                continue
            if line.endswith(":"):
                current_cat = Category(line[:-1].strip())
                self.categories.append(current_cat)
                continue

            if current_cat is None:
                raise ValueError(f"Choice outside a category at line {lineno}")
            try:
                label, constraints = split_choice(line)
            except ValueError as exc:
                raise ValueError(f"Line {lineno}: {exc}") from exc
            current_choice = Choice(label)
            current_cat.choices.append(current_choice)
            is_in_else_block = False
            for constraint in constraints:
                parts = constraint.split(maxsplit=1)
                if not parts:
                    raise ValueError(f"Empty constraint at line {lineno}")
                keyword = parts[0]
                argument = parts[1].strip() if len(parts) == 2 else ""
                if keyword in {"if", "property"} and not argument:
                    raise ValueError(f"Empty {keyword} at line {lineno}")
                if keyword == "property":
                    for name in argument.split(","):
                        prop = self._get_or_create_property(name.strip())
                        if is_in_else_block:
                            current_choice.else_props.append(prop)
                        elif current_choice.flags & Choice.IF_EXPR:
                            current_choice.if_props.append(prop)
                        else:
                            current_choice.props.append(prop)
                elif keyword == "if":
                    if current_choice.if_expr is not None:
                        raise ValueError(f"Repeated if at line {lineno}")
                    current_choice.flags |= Choice.IF_EXPR
                    current_choice.if_expr = self._parse_expression(argument)
                elif keyword == "else":
                    if current_choice.if_expr is None or is_in_else_block:
                        raise ValueError(f"Unmatched else at line {lineno}")
                    current_choice.flags |= Choice.ELSE_EXPR
                    is_in_else_block = True
                elif keyword in ("single", "error"):
                    if is_in_else_block:
                        current_choice.else_single = keyword
                    elif current_choice.flags & Choice.IF_EXPR:
                        current_choice.if_single = keyword
                    else:
                        current_choice.single = keyword
                else:
                    raise ValueError(f"Unknown TSL constraint at line {lineno}: {constraint}")

        # Some specs list group headings (e.g. "inputs" before "inputs shape").
        # A standalone empty category must not disappear from the schema.
        for cat in self.categories:
            if not cat.name or (not cat.choices and not any(
                other.choices and other.name.startswith(cat.name + " ") for other in self.categories
            )):
                raise ValueError(f"TSL category {cat.name!r} has no choices")
        self.categories = [cat for cat in self.categories if cat.choices]
        if not self.categories:
            raise ValueError("TSL contains no categories with choices")
        names = [cat.name.casefold() for cat in self.categories]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate TSL category names")
        return self.categories, self.properties

# --- TSL Validator (simulating logic from output.c) ---

class TSLValidator:
    """
    Validates a given test frame against the parsed TSL rules.
    """
    def __init__(self, categories: list[Category], properties: dict[str, Property]):
        self.categories = categories
        self.properties = properties

    def _evaluate_expression(self, expr: Expression, prop_state: dict[str, bool]) -> bool:
        """Recursively evaluates the value of an expression, simulating eval_expr."""
        if not expr:
            return False

        if expr.flags & Expression.EXPR_A:
            val_a = self._evaluate_expression(expr.exprA, prop_state)
        else:
            val_a = prop_state.get(expr.propA.name, False) if expr.propA else False
        if expr.flags & Expression.NOT_A:
            val_a = not val_a

        if expr.propB and expr.propB.name == "F":
            return val_a

        if expr.flags & Expression.EXPR_B:
            val_b = self._evaluate_expression(expr.exprB, prop_state)
        else:
            val_b = prop_state.get(expr.propB.name, False) if expr.propB else False
        if expr.flags & Expression.NOT_B:
            val_b = not val_b

        return (val_a and val_b) if (expr.flags & Expression.OP_AND) else (val_a or val_b)

    def _resolve_frame(self, frame: dict[str, str]):
        """Check the entire schema before treating violations as expected errors."""
        if not isinstance(frame, dict):
            raise ValueError("A test frame must be a mapping")
        extra = set(frame) - {category.name for category in self.categories}
        if extra:
            raise ValueError(f"Unknown categories: {sorted(extra)}")
        resolved = []
        for category in self.categories:
            value = frame.get(category.name)
            if not isinstance(value, str):
                raise ValueError(f"Missing or non-string category {category.name!r}")
            name = value.strip().rstrip(".")
            choices = [c for c in category.choices if c.name == name]
            if not choices:
                raise ValueError(f"Unknown choice {name!r} in category {category.name!r}")
            resolved.append((category.name, choices))
        return resolved

    def validate_frame(self, frame: dict[str, str], *, strict_schema=False) -> tuple[bool, str]:
        """Raise on malformed input in transfer mode, keep the standalone tuple API."""
        try:
            resolved = self._resolve_frame(frame)
        except ValueError as exc:
            if strict_schema:
                raise
            return False, f"Validation Failed: {exc}"

        state = {name: False for name in self.properties}
        for category, choices in resolved:
            # Several frameworks can declare the same spelling under different guards.
            for choice in choices:
                props = list(choice.props)
                special = choice.single
                if choice.flags & Choice.IF_EXPR:
                    if self._evaluate_expression(choice.if_expr, state):
                        props.extend(choice.if_props)
                        special = special or choice.if_single
                    elif choice.flags & Choice.ELSE_EXPR:
                        props.extend(choice.else_props)
                        special = special or choice.else_single
                    else:
                        continue
                if special:
                    return False, f"Validation Failed: {category}={choice.name!r} is marked [{special}]."
                for prop in props:
                    state[prop.name] = True
                break
            else:
                return False, f"Validation Failed: {category}={choices[0].name!r} has no satisfied condition."
        return True, "This test frame is valid."
