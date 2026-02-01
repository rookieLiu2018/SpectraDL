import re
from dataclasses import dataclass, field
from typing import Dict, Any, List

@dataclass
class TSLChoice:
    name: str
    conditions: Dict[str, List[str]] = field(default_factory=dict) # 'if', 'property', 'error'

@dataclass
class TSL:
    operator_name: str = ""
    description: str = ""
    environments: Dict[str, List[TSLChoice]] = field(default_factory=dict)
    parameters: Dict[str, List[TSLChoice]] = field(default_factory=dict)

def parse_tsl_file(filepath: str) -> TSL:

    tsl = TSL()
    current_section = None
    current_category = None
    category_indent = -1 

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.rstrip()
            if not line.strip():
                continue


            if line.startswith('### Operator name:'):
                tsl.operator_name = line.split(':', 1)[1].strip()
                continue
            if line.startswith('### Description:'):
                tsl.description = line.split(':', 1)[1].strip()
                continue

            indent = len(line) - len(line.lstrip(' '))
            

            if line.strip().endswith(':'):
                category_name = line.strip().strip(':')
                if category_name in ['Environments', 'Parameters']:
                    current_section = category_name
                    current_category = None
                    category_indent = indent 
                else:
                    current_category = category_name
                    category_indent = indent 
                    if current_section == 'Environments':
                        tsl.environments[current_category] = []
                    elif current_section == 'Parameters':
                        tsl.parameters[current_category] = []
            
            elif current_category and indent > category_indent:
                match = re.match(r'^\s*(.*?)\.\s*(\[.*\])?', line)
                if match:
                    name = match.group(1).strip()
                    constraint_str = match.group(2)
                    
                    choice = TSLChoice(name=name)
                    if constraint_str:
                        constraints = re.findall(r'\[(.*?)\]', constraint_str)
                        for const in constraints:
                            parts = const.strip().split()
                            key = parts[0]
                            values = [v.strip() for v in ' '.join(parts[1:]).split('||')]
                            choice.conditions[key] = values

                    if current_section == 'Environments':
                        tsl.environments[current_category].append(choice)
                    elif current_section == 'Parameters':
                        tsl.parameters[current_category].append(choice)
    return tsl