"""Validator: loads a scenario and runs every rule from rules.py."""
import json
import sys

from .rules import ALL_RULES


def load_scenario(path):
    """Read a scenario file. NaN and Infinity are rejected (rule 8)."""
    def reject(name):
        raise ValueError(f"non-finite number in file: {name}")
    with open(path, encoding="utf-8") as f:
        return json.load(f, parse_constant=reject)


def validate(scenario):
    """Run all rules and return a list of problems (empty means valid)."""
    if not isinstance(scenario, dict):
        return ["scenario must be a JSON object"]
    errors = []
    for number, rule in ALL_RULES:
        for message in rule(scenario):
            errors.append(f"rule {number}: {message}")
    return errors


if __name__ == "__main__":
    try:
        problems = validate(load_scenario(sys.argv[1]))
    except (OSError, ValueError, IndexError) as e:
        print("INVALID\n -", e)
        sys.exit(1)
    if problems:
        print("INVALID")
        for p in problems:
            print(" -", p)
        sys.exit(1)
    print("OK (rules 1-24)")
