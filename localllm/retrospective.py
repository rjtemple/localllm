"""Retrospective analyzer — classify Claude Code usage into optimization buckets."""

import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

# Cost estimates per 1M tokens (USD)
# Based on Anthropic pricing as of 2026
COST_PER_1M_INPUT = {
    "opus": 15.00,
    "sonnet": 3.00,
    "haiku": 0.80,
    "default": 3.00,  # assume Sonnet if unknown
}
COST_PER_1M_OUTPUT = {
    "opus": 75.00,
    "sonnet": 15.00,
    "haiku": 4.00,
    "default": 15.00,
}

# Token estimation: ~0.75 tokens per word
TOKEN_RATIO = 0.75

# These are kept for backward compat with format_report pattern extraction
DETERMINISTIC_TOOLS = {
    "Read", "Glob", "Grep", "Edit", "Write",
    "Bash",
}

DETERMINISTIC_COMMANDS = re.compile(
    r"^(git\s+(status|log|diff|branch|checkout|add|commit|push|pull|stash|show|blame)|"
    r"ls|cd|pwd|mkdir|cp|mv|rm|cat|head|tail|wc|sort|uniq|find|grep|rg|sed|awk|"
    r"chmod|chown|ln|tar|zip|unzip|curl\s+.*localhost|"
    r"npm\s+(install|run|test|build)|pip\s+(install|list)|"
    r"pytest|python\s+-m\s+pytest|make|cargo\s+(build|test|run))",
    re.IGNORECASE,
)

LOCAL_LLM_PATTERNS = re.compile(
    r"(summarize|summarise|summary|classify|categorize|reformat|rephrase|"
    r"commit message|changelog|describe this|explain this error|"
    r"what does this (mean|do)|convert .* to|translate .* to|"
    r"clean up|tidy|lint|format this)",
    re.IGNORECASE,
)


@dataclass
class Interaction:
    """A single user↔Claude interaction."""
    timestamp: str
    session_id: str
    user_text: str
    tool_calls: list[str] = field(default_factory=list)
    bash_commands: list[str] = field(default_factory=list)
    estimated_input_tokens: int = 0
    estimated_output_tokens: int = 0
    actual_input_tokens: int = 0
    actual_output_tokens: int = 0
    actual_cache_read_tokens: int = 0
    actual_cache_create_tokens: int = 0
    model: str = ""
    bucket: str = "moderate"  # trivial, simple, moderate, complex, noise


@dataclass
class RetrospectiveReport:
    """Full analysis report."""
    days_analyzed: int = 0
    sessions_analyzed: int = 0
    total_interactions: int = 0
    trivial: list[Interaction] = field(default_factory=list)
    simple: list[Interaction] = field(default_factory=list)
    moderate: list[Interaction] = field(default_factory=list)
    complex: list[Interaction] = field(default_factory=list)
    # Legacy aliases for backward compat with format_report
    deterministic: list[Interaction] = field(default_factory=list)
    local_llm: list[Interaction] = field(default_factory=list)
    claude_required: list[Interaction] = field(default_factory=list)
    deterministic_patterns: Counter = field(default_factory=Counter)
    local_llm_patterns: Counter = field(default_factory=Counter)
    api_cost_actual: Optional[float] = None


def _estimate_tokens(text: str) -> int:
    return int(len(text.split()) * TOKEN_RATIO)


def _classify_interaction(interaction: Interaction) -> str:
    """Classify based on what Claude *did* (tools, output size), not input text.

    Buckets:
      trivial  — pure lookups: 1-2 read/grep/glob calls, tiny output
      simple   — short answers or small edits: ≤3 tool calls, small output
      moderate — focused tasks: multi-tool but bounded
      complex  — deep reasoning: agent calls, many tools, or large output
    """
    text = interaction.user_text.strip()

    # Noise: interrupted requests, empty, system messages
    if not text or text.startswith("[Request interrupted"):
        return "noise"
    if text.startswith("<local-command"):
        return "noise"

    # Use actual output tokens if available, otherwise estimate
    output_tokens = interaction.actual_output_tokens
    if output_tokens == 0:
        # Fallback: estimate from tool calls (rough heuristic)
        output_tokens = max(interaction.estimated_input_tokens * 2, 200)

    tool_count = len(interaction.tool_calls)
    unique_tools = set(interaction.tool_calls)
    has_agent = "Agent" in unique_tools

    # Noise: session-start overhead with no real user text
    if not text and output_tokens < 200:
        return "noise"

    if has_agent:
        return "complex"

    lookup_tools = {"Read", "Glob", "Grep"}
    edit_tools = {"Edit", "Write"}
    simple_bash_re = re.compile(
        r"^(git\s+(status|log|diff|show|blame|stash)|ls|pwd|mkdir|wc|"
        r"sort|uniq|cat\s|head\s|tail\s|pip\s+(list|show)|which|type|file\s)",
        re.IGNORECASE,
    )
    all_bash_trivial = all(
        simple_bash_re.match(cmd.strip())
        for cmd in interaction.bash_commands
        if cmd.strip()
    ) if interaction.bash_commands else True

    # Trivial: ONLY pure lookups with at least one tool call
    if (
        tool_count >= 1
        and tool_count <= 2
        and unique_tools <= (lookup_tools | {"Bash"})
        and all_bash_trivial
        and output_tokens < 300
    ):
        return "trivial"

    # Simple: short response, few tools, no edits
    if (
        tool_count <= 3
        and output_tokens < 800
        and not (unique_tools & edit_tools)
        and all_bash_trivial
    ):
        return "simple"

    # Complex: many tools, large output, or heavy editing
    if tool_count >= 8 or output_tokens >= 3000:
        return "complex"

    return "moderate"


def _extract_deterministic_pattern(interaction: Interaction) -> str:
    """Extract a human-readable pattern name for deterministic work."""
    if interaction.bash_commands:
        for cmd in interaction.bash_commands:
            cmd = cmd.strip()
            if cmd.startswith("git "):
                subcmd = cmd.split()[1] if len(cmd.split()) > 1 else "git"
                return f"git {subcmd}"
            if cmd.startswith(("npm ", "pip ", "cargo ")):
                return cmd.split()[0] + " commands"
            if cmd.startswith(("pytest", "python -m pytest")):
                return "test runs"
    tools = set(interaction.tool_calls)
    if tools <= {"Grep", "Glob"}:
        return "file search / grep"
    if tools <= {"Read"}:
        return "file reads"
    if "Edit" in tools or "Write" in tools:
        return "file edits"
    return "simple tool ops"


def _extract_local_llm_pattern(interaction: Interaction) -> str:
    """Extract a human-readable pattern name for local-LLM work."""
    text = interaction.user_text.lower()
    if re.search(r"summar", text):
        return "summarize text/output"
    if re.search(r"classif|categoriz|triage", text):
        return "classify/triage"
    if re.search(r"commit message|changelog", text):
        return "commit message drafting"
    if re.search(r"explain|what does", text):
        return "explain code/errors"
    if re.search(r"reformat|rephrase|clean up|tidy", text):
        return "text reformatting"
    if re.search(r"convert|translate", text):
        return "format conversion"
    return "simple Q&A"


def _extract_concrete_action(interaction: Interaction) -> str:
    """Extract what actually happened — the specific file, command, or question."""
    # For bash commands, show the actual command (truncated)
    if interaction.bash_commands:
        cmd = interaction.bash_commands[0].strip()
        # Normalize paths to just filename
        cmd = re.sub(r'/[^\s]+/([^\s/]+)', r'…/\1', cmd)
        return cmd[:120]

    # For tool calls, use the user's prompt as the description
    text = interaction.user_text.strip()
    if not text:
        return "(empty prompt)"

    # Truncate to first line or 120 chars
    first_line = text.split('\n')[0].strip()
    if len(first_line) > 120:
        return first_line[:117] + "..."
    return first_line


def _group_repeated_actions(interactions: list['Interaction']) -> list[tuple[str, int, str, float]]:
    """Group interactions by concrete action, return (action, count, category, est_cost).

    Groups similar actions together using the first 60 chars as a key,
    then sorts by frequency. Returns top groups with example text.
    """
    from collections import defaultdict

    groups: dict[str, list['Interaction']] = defaultdict(list)
    for i in interactions:
        action = _extract_concrete_action(i)
        # Use a normalized key for grouping (lowercase, first 60 chars)
        key = action.lower()[:60]
        groups[key].append(i)

    results = []
    for key, group in groups.items():
        example = _extract_concrete_action(group[0])
        cost = _estimate_cost(group)
        results.append((example, len(group), group[0].bucket, cost))

    # Sort by count descending, then cost descending
    results.sort(key=lambda x: (-x[1], -x[3]))
    return results


def _parse_session_file(path: Path, cutoff: datetime) -> list[Interaction]:
    """Parse a JSONL session transcript into interactions."""
    interactions = []
    current_user_text = ""
    current_tools = []
    current_bash_cmds = []
    current_ts = ""
    current_session = ""
    current_actual_input = 0
    current_actual_output = 0
    current_actual_cache_read = 0
    current_actual_cache_create = 0
    current_model = ""

    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue

                msg_type = msg.get("type", "")
                timestamp = msg.get("timestamp", "")

                # Check if within date range
                if timestamp:
                    try:
                        msg_time = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                        if msg_time.replace(tzinfo=None) < cutoff:
                            continue
                    except (ValueError, TypeError):
                        pass

                session_id = msg.get("sessionId", "")

                if msg_type == "user":
                    # Save previous interaction if exists
                    if current_user_text:
                        interaction = Interaction(
                            timestamp=current_ts,
                            session_id=current_session,
                            user_text=current_user_text,
                            tool_calls=current_tools[:],
                            bash_commands=current_bash_cmds[:],
                            estimated_input_tokens=_estimate_tokens(current_user_text),
                            actual_input_tokens=current_actual_input,
                            actual_output_tokens=current_actual_output,
                            actual_cache_read_tokens=current_actual_cache_read,
                            actual_cache_create_tokens=current_actual_cache_create,
                            model=current_model,
                        )
                        interaction.bucket = _classify_interaction(interaction)
                        interactions.append(interaction)

                    # Start new interaction
                    content = msg.get("message", {})
                    if isinstance(content, dict):
                        current_user_text = content.get("content", "")
                        if isinstance(current_user_text, list):
                            current_user_text = " ".join(
                                block.get("text", "")
                                for block in current_user_text
                                if isinstance(block, dict) and block.get("type") == "text"
                            )
                    elif isinstance(content, str):
                        current_user_text = content
                    else:
                        current_user_text = str(content)

                    current_tools = []
                    current_bash_cmds = []
                    current_ts = timestamp
                    current_session = session_id
                    current_actual_input = 0
                    current_actual_output = 0
                    current_actual_cache_read = 0
                    current_actual_cache_create = 0
                    current_model = ""

                elif msg_type == "assistant":
                    # Extract tool calls and usage from assistant messages
                    assistant_msg = msg.get("message", {})
                    content = assistant_msg.get("content", [])
                    if isinstance(content, list):
                        for block in content:
                            if isinstance(block, dict) and block.get("type") == "tool_use":
                                tool_name = block.get("name", "")
                                current_tools.append(tool_name)
                                if tool_name == "Bash":
                                    cmd = block.get("input", {}).get("command", "")
                                    if cmd:
                                        current_bash_cmds.append(cmd)

                    # Accumulate actual token usage
                    usage = assistant_msg.get("usage", {})
                    if usage:
                        current_actual_input += usage.get("input_tokens", 0)
                        current_actual_output += usage.get("output_tokens", 0)
                        current_actual_cache_read += usage.get("cache_read_input_tokens", 0)
                        current_actual_cache_create += usage.get("cache_creation_input_tokens", 0)
                        m = assistant_msg.get("model", "")
                        if m and m != "<synthetic>":
                            current_model = m

        # Don't forget last interaction
        if current_user_text:
            interaction = Interaction(
                timestamp=current_ts,
                session_id=current_session,
                user_text=current_user_text,
                tool_calls=current_tools[:],
                bash_commands=current_bash_cmds[:],
                estimated_input_tokens=_estimate_tokens(current_user_text),
                actual_input_tokens=current_actual_input,
                actual_output_tokens=current_actual_output,
                actual_cache_read_tokens=current_actual_cache_read,
                actual_cache_create_tokens=current_actual_cache_create,
                model=current_model,
            )
            interaction.bucket = _classify_interaction(interaction)
            interactions.append(interaction)

    except (OSError, PermissionError):
        pass

    return interactions


def _try_fetch_api_costs() -> Optional[float]:
    """Try to fetch actual costs from Anthropic API. Returns None if unavailable."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None

    try:
        import httpx
        # Anthropic usage API (if available)
        resp = httpx.get(
            "https://api.anthropic.com/v1/usage",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            },
            timeout=10.0,
        )
        if resp.status_code == 200:
            data = resp.json()
            return data.get("total_cost_usd")
    except Exception:
        pass

    return None


def analyze(
    claude_dir: Path | None = None,
    days: int = 30,
) -> RetrospectiveReport:
    """Run the full retrospective analysis."""
    if claude_dir is None:
        claude_dir = Path.home() / ".claude"

    cutoff = datetime.now() - timedelta(days=days)
    report = RetrospectiveReport(days_analyzed=days)

    all_interactions: list[Interaction] = []
    session_ids = set()

    # Scan all project session files
    projects_dir = claude_dir / "projects"
    if projects_dir.exists():
        for session_file in projects_dir.rglob("*.jsonl"):
            # Skip subagent files for now (they're delegated work)
            if "subagents" in str(session_file):
                continue
            interactions = _parse_session_file(session_file, cutoff)
            all_interactions.extend(interactions)
            session_ids.update(i.session_id for i in interactions if i.session_id)

    report.sessions_analyzed = len(session_ids)
    report.total_interactions = len(all_interactions)

    # Sort into buckets
    for interaction in all_interactions:
        bucket = interaction.bucket
        if bucket == "noise":
            continue
        elif bucket == "trivial":
            report.trivial.append(interaction)
            report.deterministic.append(interaction)  # legacy
            pattern = _extract_deterministic_pattern(interaction)
            report.deterministic_patterns[pattern] += 1
        elif bucket == "simple":
            report.simple.append(interaction)
            report.local_llm.append(interaction)  # legacy
            pattern = _extract_local_llm_pattern(interaction)
            report.local_llm_patterns[pattern] += 1
        elif bucket == "moderate":
            report.moderate.append(interaction)
            report.claude_required.append(interaction)  # legacy
        elif bucket == "complex":
            report.complex.append(interaction)
            report.claude_required.append(interaction)  # legacy

    # Try API costs
    report.api_cost_actual = _try_fetch_api_costs()

    return report


def _estimate_cost(interactions: list[Interaction], model: str = "default") -> float:
    """Compute cost for a list of interactions using actual token data when available."""
    total_cost = 0.0
    for i in interactions:
        if i.actual_input_tokens or i.actual_output_tokens or i.actual_cache_read_tokens:
            # Use actual token data with correct per-model pricing
            m = i.model or "default"
            if "haiku" in m:
                tier = "haiku"
            elif "sonnet" in m:
                tier = "sonnet"
            elif "opus" in m:
                tier = "opus"
            else:
                tier = model
            total_cost += (
                i.actual_input_tokens / 1_000_000 * COST_PER_1M_INPUT.get(tier, COST_PER_1M_INPUT["default"])
                + i.actual_output_tokens / 1_000_000 * COST_PER_1M_OUTPUT.get(tier, COST_PER_1M_OUTPUT["default"])
                + i.actual_cache_read_tokens / 1_000_000 * 1.50  # cache read
                + i.actual_cache_create_tokens / 1_000_000 * 18.75  # cache create (Opus)
            )
        else:
            # Fallback to estimate
            total_input = i.estimated_input_tokens
            total_output = i.estimated_output_tokens or total_input * 2
            total_cost += (total_input / 1_000_000) * COST_PER_1M_INPUT[model]
            total_cost += (total_output / 1_000_000) * COST_PER_1M_OUTPUT[model]
    return total_cost


def generate_demo_data() -> RetrospectiveReport:
    """Generate realistic synthetic data for demo purposes."""
    import random

    # Deterministic interactions
    det_prompts = [
        "git status",
        "git log --oneline -5",
        "git diff main",
        "Find all TODO comments in src/",
        "Search for usage of getUserById",
        "List all Python files in tests/",
        "Read the config file",
        "Edit the README to update version",
    ]

    # Local LLM interactions
    local_prompts = [
        "Summarize this error log",
        "Classify this support ticket",
        "Write a commit message for these changes",
        "Explain what this function does",
        "Reformat this JSON output",
        "Convert this CSV to JSON",
        "Clean up these notes",
        "Describe the issue in this stack trace",
    ]

    # Claude-required interactions
    claude_prompts = [
        "Design the auth architecture for a SaaS app",
        "Review this code for security issues",
        "Help debug this race condition",
        "Architect a caching strategy",
        "Design the database schema",
        "Review this API design",
        "Help plan the refactoring",
        "Debug this integration test failure",
    ]

    det_tools = [("Bash", ["git status"]), ("Glob", []), ("Grep", []), ("Read", [])]
    deterministic = []
    for i in range(25):
        prompt = random.choice(det_prompts)
        tool, bash = random.choice(det_tools)
        deterministic.append(Interaction(
            timestamp=(datetime.now() - timedelta(days=random.randint(0, 29))).isoformat(),
            session_id=f"demo-session-{random.randint(1, 10)}",
            user_text=prompt,
            tool_calls=[tool],
            bash_commands=bash,
            estimated_input_tokens=random.randint(100, 500),
            estimated_output_tokens=random.randint(50, 300),
            bucket="deterministic",
        ))

    local_llm = []
    for i in range(30):
        prompt = random.choice(local_prompts)
        local_llm.append(Interaction(
            timestamp=(datetime.now() - timedelta(days=random.randint(0, 29))).isoformat(),
            session_id=f"demo-session-{random.randint(1, 10)}",
            user_text=prompt,
            tool_calls=[],
            bash_commands=[],
            estimated_input_tokens=random.randint(300, 2000),
            estimated_output_tokens=random.randint(200, 1000),
            bucket="local_llm",
        ))

    claude_required = []
    for i in range(45):
        prompt = random.choice(claude_prompts)
        claude_required.append(Interaction(
            timestamp=(datetime.now() - timedelta(days=random.randint(0, 29))).isoformat(),
            session_id=f"demo-session-{random.randint(1, 10)}",
            user_text=prompt,
            tool_calls=["LSP", "Agent"],
            bash_commands=[],
            estimated_input_tokens=random.randint(2000, 5000),
            estimated_output_tokens=random.randint(1000, 3000),
            bucket="claude",
        ))

    report = RetrospectiveReport(
        days_analyzed=30,
        sessions_analyzed=10,
        total_interactions=100,
        deterministic=deterministic,
        local_llm=local_llm,
        claude_required=claude_required,
    )

    # Extract patterns
    for interaction in deterministic:
        pattern = _extract_deterministic_pattern(interaction)
        report.deterministic_patterns[pattern] += 1

    for interaction in local_llm:
        pattern = _extract_local_llm_pattern(interaction)
        report.local_llm_patterns[pattern] += 1

    return report


def anonymize_report(report: RetrospectiveReport) -> RetrospectiveReport:
    """Create an anonymized copy of the report for client presentations."""
    # Create a copy
    anon = RetrospectiveReport(
        days_analyzed=report.days_analyzed,
        sessions_analyzed=report.sessions_analyzed,
        total_interactions=report.total_interactions,
        deterministic=[
            Interaction(
                timestamp=i.timestamp,
                session_id=f"SESSION-{hash(i.session_id) % 10000}",
                user_text=f"[Deterministic operation]",
                tool_calls=i.tool_calls,
                bash_commands=[],
                estimated_input_tokens=i.estimated_input_tokens,
                estimated_output_tokens=i.estimated_output_tokens,
                bucket=i.bucket,
            )
            for i in report.deterministic
        ],
        local_llm=[
            Interaction(
                timestamp=i.timestamp,
                session_id=f"SESSION-{hash(i.session_id) % 10000}",
                user_text=f"[Local LLM operation]",
                tool_calls=i.tool_calls,
                bash_commands=[],
                estimated_input_tokens=i.estimated_input_tokens,
                estimated_output_tokens=i.estimated_output_tokens,
                bucket=i.bucket,
            )
            for i in report.local_llm
        ],
        claude_required=[
            Interaction(
                timestamp=i.timestamp,
                session_id=f"SESSION-{hash(i.session_id) % 10000}",
                user_text=f"[Claude-required reasoning]",
                tool_calls=i.tool_calls,
                bash_commands=[],
                estimated_input_tokens=i.estimated_input_tokens,
                estimated_output_tokens=i.estimated_output_tokens,
                bucket=i.bucket,
            )
            for i in report.claude_required
        ],
        deterministic_patterns=report.deterministic_patterns.copy(),
        local_llm_patterns=report.local_llm_patterns.copy(),
        api_cost_actual=report.api_cost_actual,
    )
    return anon


def format_report(report: RetrospectiveReport) -> str:
    """Format the report as a human-readable string."""
    lines = []
    lines.append(f"=== LocalLLM Usage Report (last {report.days_analyzed} days) ===")
    lines.append("")
    lines.append(f"Sessions analyzed: {report.sessions_analyzed}")
    lines.append(f"Total interactions: {report.total_interactions}")

    if report.total_interactions == 0:
        lines.append("")
        lines.append("No interactions found. Make sure Claude Code session data exists at ~/.claude/projects/")
        return "\n".join(lines)

    n_trivial = len(report.trivial)
    n_simple = len(report.simple)
    n_moderate = len(report.moderate)
    n_complex = len(report.complex)
    total = n_trivial + n_simple + n_moderate + n_complex
    if total == 0:
        total = 1  # avoid div by zero

    cost_trivial = _estimate_cost(report.trivial)
    cost_simple = _estimate_cost(report.simple)
    cost_moderate = _estimate_cost(report.moderate)
    cost_complex = _estimate_cost(report.complex)
    total_cost = cost_trivial + cost_simple + cost_moderate + cost_complex

    lines.append("")
    lines.append("COMPLEXITY BREAKDOWN:")
    lines.append(f"  Trivial  (pure lookups)           {n_trivial:>4}  ({n_trivial*100//total:>2}%)  ${cost_trivial:.2f}")
    lines.append(f"  Simple   (short answers/edits)    {n_simple:>4}  ({n_simple*100//total:>2}%)  ${cost_simple:.2f}")
    lines.append(f"  Moderate (focused tasks)          {n_moderate:>4}  ({n_moderate*100//total:>2}%)  ${cost_moderate:.2f}")
    lines.append(f"  Complex  (deep reasoning/agents)  {n_complex:>4}  ({n_complex*100//total:>2}%)  ${cost_complex:.2f}")
    lines.append(f"  TOTAL                                        ${total_cost:.2f}")

    # Cost breakdown by what could be cheaper
    offloadable = cost_trivial + cost_simple
    if total_cost > 0:
        lines.append("")
        lines.append(f"POTENTIAL SAVINGS: ${offloadable:.2f} ({offloadable*100/total_cost:.0f}% of total)")
        lines.append(f"  → Trivial (automate with scripts): ${cost_trivial:.2f}")
        lines.append(f"  → Simple (offload to local LLM):   ${cost_simple:.2f}")

    # Top expensive interactions
    all_sorted = sorted(
        report.trivial + report.simple + report.moderate + report.complex,
        key=lambda i: _estimate_cost([i]),
        reverse=True,
    )
    if all_sorted:
        lines.append("")
        lines.append("TOP 10 MOST EXPENSIVE INTERACTIONS:")
        for i, interaction in enumerate(all_sorted[:10], 1):
            cost = _estimate_cost([interaction])
            first_line = interaction.user_text.split('\n')[0].strip()[:80]
            tokens = interaction.actual_input_tokens + interaction.actual_output_tokens
            lines.append(f"  {i:>2}. ${cost:.2f}  [{interaction.bucket:>8}]  {tokens:>7} tok  {first_line}")

    if report.api_cost_actual is not None:
        lines.append("")
        lines.append(f"API Usage (from Anthropic): ${report.api_cost_actual:.2f} actual")

    return "\n".join(lines)


def format_report_html(report: RetrospectiveReport) -> str:
    """Format the report as an HTML document for client presentations."""
    n_det = len(report.deterministic)
    n_llm = len(report.local_llm)
    n_claude = len(report.claude_required)
    total = report.total_interactions

    cost_det = _estimate_cost(report.deterministic)
    cost_llm = _estimate_cost(report.local_llm)
    cost_claude = _estimate_cost(report.claude_required)
    savings = cost_det + cost_llm
    total_cost = cost_det + cost_llm + cost_claude

    det_pct = (n_det * 100 // total) if total > 0 else 0
    llm_pct = (n_llm * 100 // total) if total > 0 else 0
    claude_pct = (n_claude * 100 // total) if total > 0 else 0
    savings_pct = int(savings * 100 / total_cost) if total_cost > 0 else 0

    deterministic_list = "".join(
        f"<li>{pattern} — {count} occurrences</li>"
        for pattern, count in report.deterministic_patterns.most_common(5)
    )
    local_llm_list = "".join(
        f"<li>{pattern} — {count} occurrences</li>"
        for pattern, count in report.local_llm_patterns.most_common(5)
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LocalLLM Retrospective Report</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: #333;
            background: #f5f5f5;
            margin: 0;
            padding: 20px;
        }}
        .container {{
            max-width: 900px;
            margin: 0 auto;
            background: white;
            border-radius: 8px;
            padding: 40px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #1a73e8;
            margin-top: 0;
        }}
        h2 {{
            color: #34a853;
            margin-top: 30px;
            border-bottom: 2px solid #34a853;
            padding-bottom: 10px;
        }}
        .metrics {{
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 20px;
            margin: 20px 0;
        }}
        .metric {{
            background: #f9f9f9;
            padding: 15px;
            border-radius: 4px;
            border-left: 4px solid #1a73e8;
        }}
        .metric.saving {{
            border-left-color: #34a853;
        }}
        .metric-label {{
            font-size: 12px;
            color: #666;
            text-transform: uppercase;
        }}
        .metric-value {{
            font-size: 24px;
            font-weight: bold;
            color: #1a73e8;
            margin: 5px 0;
        }}
        .metric.saving .metric-value {{
            color: #34a853;
        }}
        .breakdown {{
            margin: 20px 0;
        }}
        .bucket {{
            margin: 15px 0;
            padding: 12px;
            background: #f0f7ff;
            border-radius: 4px;
        }}
        .bucket-title {{
            font-weight: bold;
            color: #1a73e8;
        }}
        .bucket-stats {{
            font-size: 14px;
            color: #666;
            margin-top: 5px;
        }}
        .savings-card {{
            background: linear-gradient(135deg, #34a853, #0d9f4f);
            color: white;
            padding: 20px;
            border-radius: 8px;
            margin: 20px 0;
            text-align: center;
        }}
        .savings-amount {{
            font-size: 32px;
            font-weight: bold;
            margin: 10px 0;
        }}
        .savings-pct {{
            font-size: 18px;
            opacity: 0.9;
        }}
        ul {{
            margin: 10px 0;
            padding-left: 20px;
        }}
        li {{
            margin: 5px 0;
            font-size: 14px;
        }}
        .footer {{
            margin-top: 40px;
            padding-top: 20px;
            border-top: 1px solid #eee;
            font-size: 12px;
            color: #999;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>LocalLLM Retrospective Report</h1>
        <p>Analysis period: <strong>{report.days_analyzed} days</strong> | Sessions: <strong>{report.sessions_analyzed}</strong> | Interactions: <strong>{report.total_interactions}</strong></p>

        <h2>Usage Breakdown</h2>
        <div class="breakdown">
            <div class="bucket">
                <div class="bucket-title">🤖 Deterministic Work</div>
                <div class="bucket-stats">{n_det} interactions ({det_pct}%) — ~${cost_det:.2f} potential savings</div>
                <p style="font-size: 12px; margin: 5px 0; color: #666;">Can be automated with Python scripts</p>
            </div>
            <div class="bucket">
                <div class="bucket-title">🏠 Local LLM Work</div>
                <div class="bucket-stats">{n_llm} interactions ({llm_pct}%) — ~${cost_llm:.2f} potential savings</div>
                <p style="font-size: 12px; margin: 5px 0; color: #666;">Can run on local models (Ollama, llama.cpp)</p>
            </div>
            <div class="bucket">
                <div class="bucket-title">✨ Claude-Required Work</div>
                <div class="bucket-stats">{n_claude} interactions ({claude_pct}%) — ~${cost_claude:.2f}</div>
                <p style="font-size: 12px; margin: 5px 0; color: #666;">Worth the cost — architecture, complex reasoning, security</p>
            </div>
        </div>

        <div class="savings-card">
            <div class="savings-pct">Potential Monthly Savings</div>
            <div class="savings-amount">${savings:.2f}</div>
            <div class="savings-pct">{savings_pct}% reduction</div>
        </div>

        <h2>Optimization Opportunities</h2>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 30px;">
            <div>
                <h3 style="color: #ea4335; margin-top: 0;">Automate Deterministic Tasks</h3>
                <p style="color: #666; font-size: 14px;">Replace with Python scripts or shell commands</p>
                <ul>
                    {deterministic_list if deterministic_list else "<li>No patterns found</li>"}
                </ul>
            </div>
            <div>
                <h3 style="color: #fbbc04; margin-top: 0;">Move to Local LLM</h3>
                <p style="color: #666; font-size: 14px;">Run on Ollama or llama.cpp instead of Claude</p>
                <ul>
                    {local_llm_list if local_llm_list else "<li>No patterns found</li>"}
                </ul>
            </div>
        </div>

        <div class="footer">
            <p>Report generated by LocalLLM — Save 50-60% on Claude API costs by routing work to where it actually belongs.</p>
        </div>
    </div>
</body>
</html>"""
    return html
