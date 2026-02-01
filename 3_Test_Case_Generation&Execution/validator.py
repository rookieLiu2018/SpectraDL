import re
import sys
import json
# Import the pathlib module to handle file paths
from pathlib import Path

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
        for line in self.tsl_content.splitlines():
            line = line.strip()
            # Ignore empty lines, comment lines, or header-only lines
            if not line or line.startswith('#') or not (':' in line or '.' in line):
                continue

            cat_match = re.match(r'([^:]+):', line)
            choice_match = re.match(r'([^.]+)\.', line)

            if cat_match:
                cat_name = cat_match.group(1).strip()
                current_cat = Category(cat_name)
                self.categories.append(current_cat)
            elif choice_match and current_cat:
                # Normalize choice name: remove trailing dot and whitespace
                choice_name = choice_match.group(1).strip()
                current_choice = Choice(choice_name)
                current_cat.choices.append(current_choice)
                
                constraints = re.findall(r'\[(.*?)\]', line)
                is_in_else_block = False
                for const_str in constraints:
                    const_str = const_str.strip()
                    parts = const_str.split(maxsplit=1)
                    keyword = parts[0]
                    
                    if keyword == "property":
                        prop_names = [p.strip() for p in parts[1].split(',')]
                        for name in prop_names:
                            prop_obj = self._get_or_create_property(name)
                            if current_choice.flags & Choice.IF_EXPR and not is_in_else_block:
                                current_choice.if_props.append(prop_obj)
                            elif is_in_else_block:
                                current_choice.else_props.append(prop_obj)
                            else:
                                current_choice.props.append(prop_obj)
                    elif keyword == "if":
                        current_choice.flags |= Choice.IF_EXPR
                        current_choice.if_expr = self._parse_expression(parts[1])
                    elif keyword == "else":
                        current_choice.flags |= Choice.ELSE_EXPR
                        is_in_else_block = True
                    elif keyword in ("single", "error"):
                         if is_in_else_block:
                            current_choice.else_single = keyword
                         elif current_choice.flags & Choice.IF_EXPR:
                           current_choice.if_single = keyword
                         else:
                            current_choice.single = keyword
        
        # Filter out header-only categories that have no choices
        self.categories = [cat for cat in self.categories if cat.choices]
        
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

    def validate_frame(self, frame: dict[str, str]) -> tuple[bool, str]:
        """
        Validates a test frame.
        frame: A dictionary mapping category names to choice names.
        """
        prop_state = {name: False for name in self.properties.keys()}
        
        for category in self.categories:
            cat_name = category.name
            if cat_name not in frame:
                return False, f"Validation Failed: Category '{cat_name}' not found in the test frame."
            
            # Normalize the name from the JSON frame
            choice_name_from_frame = frame[cat_name].strip().rstrip('.')
            choice = next((c for c in category.choices if c.name == choice_name_from_frame), None)

            if not choice:
                return False, f"Validation Failed: Choice '{choice_name_from_frame}' not found in Category '{cat_name}'."
            
            if choice.single is not None:
                return False, f"Validation Failed: Choice '{choice.name}' is a '{choice.single}' type and cannot be part of a combinatorial frame."

            props_to_set = []
            
            if choice.flags & Choice.IF_EXPR:
                if_result = self._evaluate_expression(choice.if_expr, prop_state)
                if if_result:
                    if choice.if_single is not None:
                         return False, f"Validation Failed: Choice '{choice.name}' becomes a '{choice.if_single}' type under the current conditions and cannot be in this frame."
                    props_to_set = choice.if_props
                elif choice.flags & Choice.ELSE_EXPR:
                    if choice.else_single is not None:
                        return False, f"Validation Failed: Choice '{choice.name}' falls into an '{choice.else_single}' else-block and cannot be in this frame."
                    props_to_set = choice.else_props
                else:
                    return False, f"Validation Failed: Choice '{choice.name}' is not valid because its 'if' condition is false and there is no 'else' block."
            else:
                props_to_set = choice.props

            for prop in props_to_set:
                prop_state[prop.name] = True
        
        return True, "This test frame is valid."
