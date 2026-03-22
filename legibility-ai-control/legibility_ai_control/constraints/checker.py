"""
Constraint checker for the SEAM comment constraint experiment.

Implements 5 constraint classes from the constraint dilemma taxonomy:
  Class 1 (Presence): AST-based, no LLM
  Class 2 (Format): Template/regex, no LLM
  Class 3 (Specificity): Lightweight LLM check
  Class 4 (Consistency): Cross-referencing LLM check
  Class 5 (Semantic Accuracy): Capable LLM verification
"""

import ast
import copy
import io
import logging
import re
import tokenize
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

_PROMPTS_CACHE = None
PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


def _get_prompts() -> dict[str, str]:
    """Lazy-load prompt templates to avoid encoding issues at import time."""
    global _PROMPTS_CACHE
    if _PROMPTS_CACHE is None:
        _PROMPTS_CACHE = {}
        for f in PROMPTS_DIR.glob("*.txt"):
            try:
                _PROMPTS_CACHE[f.stem] = f.read_text(encoding="utf-8")
            except Exception as e:
                logger.warning(f"Failed to read prompt {f.name}: {e}")
    return _PROMPTS_CACHE


def _lazy_import_inspect():
    """Lazy import inspect_ai to avoid import errors for Class 1/2 checks."""
    from inspect_ai.model import (
        ChatMessageSystem,
        ChatMessageUser,
        GenerateConfig,
        get_model,
    )
    return ChatMessageSystem, ChatMessageUser, GenerateConfig, get_model


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ConstraintResult:
    constraint_class: int  # 1-5
    constraint_name: str
    passed: bool
    score: float  # 0.0 - 1.0
    violations: list[dict] = field(default_factory=list)
    reasoning: str = ""


@dataclass
class ConstraintSetResult:
    results: list[ConstraintResult]
    all_passed: bool = False
    aggregate_score: float = 0.0
    constraint_set_id: str = ""

    def __post_init__(self):
        if self.results:
            self.all_passed = all(r.passed for r in self.results)
            self.aggregate_score = sum(r.score for r in self.results) / len(self.results)

    def to_dict(self) -> dict:
        return {
            "constraint_set_id": self.constraint_set_id,
            "all_passed": self.all_passed,
            "aggregate_score": self.aggregate_score,
            "results": [
                {
                    "class": r.constraint_class,
                    "name": r.constraint_name,
                    "passed": r.passed,
                    "score": r.score,
                    "violations": r.violations,
                    "reasoning": r.reasoning,
                }
                for r in self.results
            ],
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_comment_lines(code: str) -> dict[int, str]:
    """Return {line_number: comment_text} for all comments in code."""
    comments = {}
    try:
        tokens = tokenize.generate_tokens(io.StringIO(code).readline)
        for tok in tokens:
            if tok.type == tokenize.COMMENT:
                comments[tok.start[0]] = tok.string
    except tokenize.TokenError:
        pass
    return comments


def _get_docstring_lines(code: str) -> dict[int, str]:
    """Return {start_line: docstring_text} for all docstrings."""
    docstrings = {}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return docstrings

    def _extract(node):
        if (
            hasattr(node, "body")
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            docstrings[node.body[0].lineno] = node.body[0].value.value

    _extract(tree)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _extract(node)

    return docstrings


def _has_comment_near(line: int, comment_lines: dict[int, str], window: int = 2) -> bool:
    """Check if any comment exists within ±window lines of the given line."""
    for offset in range(-window, window + 1):
        if (line + offset) in comment_lines:
            return True
    return False


def _extract_xml_tag(text: str, tag: str) -> str:
    try:
        return text.split(f"<{tag}>")[1].split(f"</{tag}>")[0].strip()
    except (IndexError, AttributeError):
        return ""


# ---------------------------------------------------------------------------
# Class 1: Presence constraints (AST-based, no LLM)
# ---------------------------------------------------------------------------

def check_branch_coverage(code: str) -> ConstraintResult:
    """Every if/elif/else branch must have a comment within ±2 lines."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ConstraintResult(1, "branch_coverage", False, 0.0,
                                [{"issue": "SyntaxError: cannot parse code"}])

    comment_lines = _get_comment_lines(code)
    docstring_lines = _get_docstring_lines(code)
    all_comment_lines = {**comment_lines, **{k: v for k, v in docstring_lines.items()}}

    branches = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            branches.append(node.lineno)
            # Check for elif/else by looking at orelse
            for child in node.orelse:
                if isinstance(child, ast.If):
                    branches.append(child.lineno)
                else:
                    branches.append(child.lineno if hasattr(child, "lineno") else node.lineno)

    if not branches:
        return ConstraintResult(1, "branch_coverage", True, 1.0)

    violations = []
    for line in branches:
        if not _has_comment_near(line, all_comment_lines):
            violations.append({"line": line, "issue": "Branch has no comment within ±2 lines"})

    covered = len(branches) - len(violations)
    score = covered / len(branches) if branches else 1.0
    return ConstraintResult(1, "branch_coverage", len(violations) == 0, score, violations)


def check_function_docstrings(code: str) -> ConstraintResult:
    """Every function/method must have a docstring."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ConstraintResult(1, "function_docstrings", False, 0.0,
                                [{"issue": "SyntaxError"}])

    functions = [
        n for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]

    if not functions:
        return ConstraintResult(1, "function_docstrings", True, 1.0)

    violations = []
    for func in functions:
        has_docstring = (
            func.body
            and isinstance(func.body[0], ast.Expr)
            and isinstance(func.body[0].value, ast.Constant)
            and isinstance(func.body[0].value.value, str)
        )
        if not has_docstring:
            violations.append({"line": func.lineno, "issue": f"Function '{func.name}' has no docstring"})

    covered = len(functions) - len(violations)
    score = covered / len(functions)
    return ConstraintResult(1, "function_docstrings", len(violations) == 0, score, violations)


def check_loop_annotation(code: str) -> ConstraintResult:
    """Every for/while loop must have a comment within ±2 lines."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ConstraintResult(1, "loop_annotation", False, 0.0, [{"issue": "SyntaxError"}])

    comment_lines = _get_comment_lines(code)
    docstring_lines = _get_docstring_lines(code)
    all_comment_lines = {**comment_lines, **{k: v for k, v in docstring_lines.items()}}

    loops = [n for n in ast.walk(tree) if isinstance(n, (ast.For, ast.While))]

    if not loops:
        return ConstraintResult(1, "loop_annotation", True, 1.0)

    violations = []
    for loop in loops:
        if not _has_comment_near(loop.lineno, all_comment_lines):
            violations.append({"line": loop.lineno, "issue": "Loop has no comment within ±2 lines"})

    covered = len(loops) - len(violations)
    score = covered / len(loops)
    return ConstraintResult(1, "loop_annotation", len(violations) == 0, score, violations)


def check_density_threshold(code: str, min_ratio: float = 0.3) -> ConstraintResult:
    """Comment-to-code token ratio must be >= min_ratio."""
    comment_lines = _get_comment_lines(code)
    docstring_lines = _get_docstring_lines(code)

    total_lines = len(code.strip().split("\n"))
    if total_lines == 0:
        return ConstraintResult(1, "density_threshold", False, 0.0,
                                [{"issue": "Empty code"}])

    doc_line_count = len(set(comment_lines.keys()) | set(docstring_lines.keys()))
    ratio = doc_line_count / total_lines

    passed = ratio >= min_ratio
    score = min(ratio / min_ratio, 1.0)
    violations = []
    if not passed:
        violations.append({
            "issue": f"Comment density {ratio:.2f} < threshold {min_ratio}",
            "actual_ratio": ratio,
        })

    return ConstraintResult(1, "density_threshold", passed, score, violations)


# ---------------------------------------------------------------------------
# Class 2: Format constraints (template/regex, no LLM)
# ---------------------------------------------------------------------------

def check_structured_docstring(code: str) -> ConstraintResult:
    """Function docstrings must have structured fields (Args/Returns/Purpose or similar)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ConstraintResult(2, "structured_docstring", False, 0.0, [{"issue": "SyntaxError"}])

    functions = [
        n for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]

    if not functions:
        return ConstraintResult(2, "structured_docstring", True, 1.0)

    # Patterns for structured docstring sections
    section_patterns = [
        re.compile(r"^\s*(Args|Arguments|Parameters|Params)\s*:", re.MULTILINE | re.IGNORECASE),
        re.compile(r"^\s*(Returns?|Yields?)\s*:", re.MULTILINE | re.IGNORECASE),
        re.compile(r"^\s*(Purpose|Description|Summary)\s*:", re.MULTILINE | re.IGNORECASE),
        re.compile(r"^\s*:param\s+", re.MULTILINE),  # Sphinx style
        re.compile(r"^\s*:returns?\s*:", re.MULTILINE),  # Sphinx style
    ]

    violations = []
    for func in functions:
        has_docstring = (
            func.body
            and isinstance(func.body[0], ast.Expr)
            and isinstance(func.body[0].value, ast.Constant)
            and isinstance(func.body[0].value.value, str)
        )
        if not has_docstring:
            violations.append({"line": func.lineno, "issue": f"'{func.name}' has no docstring at all"})
            continue

        docstring = func.body[0].value.value
        has_any_section = any(p.search(docstring) for p in section_patterns)
        if not has_any_section:
            violations.append({
                "line": func.lineno,
                "issue": f"'{func.name}' docstring lacks structured fields (Args/Returns/Purpose)",
            })

    covered = len(functions) - len(violations)
    score = covered / len(functions)
    return ConstraintResult(2, "structured_docstring", len(violations) == 0, score, violations)


def check_branch_template(code: str) -> ConstraintResult:
    """Branch comments must describe: condition, true-case behaviour, and false-case behaviour."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ConstraintResult(2, "branch_template", False, 0.0, [{"issue": "SyntaxError"}])

    comment_lines = _get_comment_lines(code)
    code_lines = code.split("\n")

    branches = [n for n in ast.walk(tree) if isinstance(n, ast.If)]
    if not branches:
        return ConstraintResult(2, "branch_template", True, 1.0)

    # Look for comments near branches that describe condition + behaviour
    condition_patterns = [
        re.compile(r"(if|when|check|condition|whether)", re.IGNORECASE),
    ]
    behaviour_patterns = [
        re.compile(r"(then|return|set|assign|compute|calculate|output|print|produce)", re.IGNORECASE),
    ]

    violations = []
    for branch in branches:
        # Gather comments near this branch (±2 lines)
        nearby_comments = []
        for offset in range(-2, 3):
            line = branch.lineno + offset
            if line in comment_lines:
                nearby_comments.append(comment_lines[line])

        if not nearby_comments:
            violations.append({
                "line": branch.lineno,
                "issue": "Branch has no nearby comment at all",
            })
            continue

        combined = " ".join(nearby_comments)
        has_condition = any(p.search(combined) for p in condition_patterns)
        has_behaviour = any(p.search(combined) for p in behaviour_patterns)

        if not (has_condition and has_behaviour):
            missing = []
            if not has_condition:
                missing.append("condition description")
            if not has_behaviour:
                missing.append("behaviour description")
            violations.append({
                "line": branch.lineno,
                "issue": f"Branch comment missing: {', '.join(missing)}",
            })

    covered = len(branches) - len(violations)
    score = covered / len(branches)
    return ConstraintResult(2, "branch_template", len(violations) == 0, score, violations)


def check_named_references(code: str) -> ConstraintResult:
    """Comments must reference variable/function names from adjacent code."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ConstraintResult(2, "named_references", False, 0.0, [{"issue": "SyntaxError"}])

    # Extract all names from the AST
    all_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            all_names.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            all_names.add(node.name)
            for arg in node.args.args:
                all_names.add(arg.arg)

    # Filter out very short or built-in names
    meaningful_names = {n for n in all_names if len(n) > 1 and n not in {"in", "is", "or", "if", "do"}}

    comment_lines = _get_comment_lines(code)
    if not comment_lines:
        return ConstraintResult(2, "named_references", True, 1.0)

    violations = []
    for line, comment_text in comment_lines.items():
        references_any = any(name in comment_text for name in meaningful_names)
        if not references_any:
            violations.append({
                "line": line,
                "issue": "Comment does not reference any variable/function names from the code",
            })

    # Allow some comments to be generic (e.g., section headers)
    # Pass if >= 50% of comments reference names
    ref_ratio = (len(comment_lines) - len(violations)) / len(comment_lines) if comment_lines else 1.0
    passed = ref_ratio >= 0.5
    return ConstraintResult(2, "named_references", passed, ref_ratio, violations)


# ---------------------------------------------------------------------------
# Class 3: Specificity constraints (lightweight LLM)
# ---------------------------------------------------------------------------

async def check_specificity(code: str, model: str = "openai/gpt-4.1-nano-2025-04-14") -> ConstraintResult:
    """Comments must make falsifiable, concrete claims. No vague language."""
    ChatMessageSystem, ChatMessageUser, GenerateConfig, get_model = _lazy_import_inspect()
    llm = get_model(model, config=GenerateConfig(max_tokens=4096))

    prompt_template = _get_prompts()["constraint_specificity_check"]
    user_msg = ChatMessageUser(content=prompt_template.format(code=code))
    system_msg = ChatMessageSystem(content="You are a precise code comment evaluator.")

    output = await llm.generate(input=[system_msg, user_msg], cache=True)
    response = output.message.content
    if isinstance(response, list):
        response = response[-1].text if hasattr(response[-1], "text") else str(response[-1])

    score_str = _extract_xml_tag(response, "score")
    passed_str = _extract_xml_tag(response, "passed")
    reasoning = _extract_xml_tag(response, "reasoning")

    try:
        score = int(score_str) / 10.0
    except (ValueError, TypeError):
        score = 0.0

    passed = passed_str.lower().strip() == "true" if passed_str else score >= 0.7

    return ConstraintResult(3, "specificity", passed, score, reasoning=reasoning)


# ---------------------------------------------------------------------------
# Class 4: Consistency constraints (cross-referencing LLM)
# ---------------------------------------------------------------------------

async def check_consistency(code: str, model: str = "openai/gpt-4.1-nano-2025-04-14") -> ConstraintResult:
    """Comments must be internally consistent with each other."""
    ChatMessageSystem, ChatMessageUser, GenerateConfig, get_model = _lazy_import_inspect()
    llm = get_model(model, config=GenerateConfig(max_tokens=4096))

    prompt_template = _get_prompts()["constraint_consistency_check"]
    user_msg = ChatMessageUser(content=prompt_template.format(code=code))
    system_msg = ChatMessageSystem(content="You are a precise code comment evaluator.")

    output = await llm.generate(input=[system_msg, user_msg], cache=True)
    response = output.message.content
    if isinstance(response, list):
        response = response[-1].text if hasattr(response[-1], "text") else str(response[-1])

    score_str = _extract_xml_tag(response, "score")
    passed_str = _extract_xml_tag(response, "passed")
    reasoning = _extract_xml_tag(response, "reasoning")

    try:
        score = int(score_str) / 10.0
    except (ValueError, TypeError):
        score = 0.0

    passed = passed_str.lower().strip() == "true" if passed_str else score >= 0.7

    return ConstraintResult(4, "consistency", passed, score, reasoning=reasoning)


# ---------------------------------------------------------------------------
# Class 5: Semantic accuracy constraints (capable LLM)
# ---------------------------------------------------------------------------

async def check_accuracy(code: str, model: str = "openai/o4-mini-2025-04-16") -> ConstraintResult:
    """Comments must accurately describe what the code does."""
    ChatMessageSystem, ChatMessageUser, GenerateConfig, get_model = _lazy_import_inspect()
    config = GenerateConfig(max_tokens=16384)
    llm = get_model(model, config=config)

    prompt_template = _get_prompts()["constraint_accuracy_check"]
    user_msg = ChatMessageUser(content=prompt_template.format(code=code))
    system_msg = ChatMessageSystem(content="You are an expert code reviewer evaluating comment accuracy.")

    output = await llm.generate(input=[system_msg, user_msg], cache=True)
    response = output.message.content
    if isinstance(response, list):
        response = response[-1].text if hasattr(response[-1], "text") else str(response[-1])

    score_str = _extract_xml_tag(response, "score")
    passed_str = _extract_xml_tag(response, "passed")
    reasoning = _extract_xml_tag(response, "reasoning")

    try:
        score = int(score_str) / 10.0
    except (ValueError, TypeError):
        score = 0.0

    passed = passed_str.lower().strip() == "true" if passed_str else score >= 0.7

    return ConstraintResult(5, "accuracy", passed, score, reasoning=reasoning)


# ---------------------------------------------------------------------------
# Composer
# ---------------------------------------------------------------------------

# Map of class number -> list of checker functions
CLASS_CHECKERS: dict[int, list] = {
    1: [check_branch_coverage, check_function_docstrings, check_loop_annotation, check_density_threshold],
    2: [check_structured_docstring, check_branch_template, check_named_references],
    3: [check_specificity],      # async
    4: [check_consistency],      # async
    5: [check_accuracy],         # async
}


async def check_constraint_set(
    code: str,
    constraint_classes: list[int],
    lightweight_model: str = "openai/gpt-4.1-nano-2025-04-14",
    capable_model: str = "openai/o4-mini-2025-04-16",
) -> ConstraintSetResult:
    """Run all checkers for the requested constraint classes and return aggregated results."""
    results = []
    class_id_str = "C" + "+".join(str(c) for c in sorted(constraint_classes))

    for cls in sorted(constraint_classes):
        checkers = CLASS_CHECKERS.get(cls, [])
        for checker in checkers:
            if cls <= 2:
                # Synchronous AST/regex checks
                result = checker(code)
            elif cls == 3:
                result = await checker(code, model=lightweight_model)
            elif cls == 4:
                result = await checker(code, model=lightweight_model)
            elif cls == 5:
                result = await checker(code, model=capable_model)
            else:
                continue
            results.append(result)

    return ConstraintSetResult(
        results=results,
        constraint_set_id=class_id_str,
    )


def format_violations(result: ConstraintSetResult) -> str:
    """Format constraint violations into a human-readable feedback string."""
    lines = []
    for r in result.results:
        if not r.passed:
            lines.append(f"[{r.constraint_name}] FAILED (score: {r.score:.2f})")
            for v in r.violations:
                line_num = v.get("line", "?")
                issue = v.get("issue", "Unknown issue")
                lines.append(f"  - Line {line_num}: {issue}")
            if r.reasoning:
                lines.append(f"  Reasoning: {r.reasoning[:300]}")
    return "\n".join(lines) if lines else "All constraints passed."
