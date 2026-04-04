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

# Tool calls that signal deterministic work
DETERMINISTIC_TOOLS = {
    "Read", "Glob", "Grep", "Edit", "Write",
    "Bash",  # further classified by command content
}

# Bash commands that are clearly deterministic
DETERMINISTIC_COMMANDS = re.compile(
    r"^(git\s+(status|log|diff|branch|checkout|add|commit|push|pull|stash|show|blame)|"
    r"ls|cd|pwd|mkdir|cp|mv|rm|cat|head|tail|wc|sort|uniq|find|grep|rg|sed|awk|"
    r"chmod|chown|ln|tar|zip|unzip|curl\s+.*localhost|"
    r"npm\s+(install|run|test|build)|pip\s+(install|list)|"
    r"pytest|python\s+-m\s+pytest|make|cargo\s+(build|test|run))",
    re.IGNORECASE,
)

# Patterns suggesting local-LLM-level work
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
    bucket: str = "claude"  # deterministic, local_llm, or claude


@dataclass
class RetrospectiveReport:
    """Full analysis report."""
    days_analyzed: int = 0
    sessions_analyzed: int = 0
    total_interactions: int = 0
    deterministic: list[Interaction] = field(default_factory=list)
    local_llm: list[Interaction] = field(default_factory=list)
    claude_required: list[Interaction] = field(default_factory=list)
    deterministic_patterns: Counter = field(default_factory=Counter)
    local_llm_patterns: Counter = field(default_factory=Counter)
    api_cost_actual: Optional[float] = None


def _estimate_tokens(text: str) -> int:
    return int(len(text.split()) * TOKEN_RATIO)


def _classify_interaction(interaction: Interaction) -> str:
    """Classify a single interaction into a bucket."""
    # If ALL tool calls are deterministic and no substantial user reasoning needed
    if interaction.tool_calls:
        non_deterministic = [t for t in interaction.tool_calls if t not in DETERMINISTIC_TOOLS]
        if not non_deterministic:
            # Check if bash commands are all simple
            if interaction.bash_commands:
                all_simple = all(
                    DETERMINISTIC_COMMANDS.match(cmd.strip())
                    for cmd in interaction.bash_commands
                    if cmd.strip()
                )
                if all_simple:
                    return "deterministic"
            elif interaction.tool_calls:
                # Pure file ops (Read, Grep, Glob, Edit, Write) with no Bash
                return "deterministic"

    # Check if the user's request matches local-LLM patterns
    if LOCAL_LLM_PATTERNS.search(interaction.user_text):
        # Short interactions with simple asks
        if interaction.estimated_input_tokens < 5000:
            return "local_llm"

    # Short, simple interactions without complex tool chains
    if (interaction.estimated_input_tokens < 500
            and len(interaction.tool_calls) <= 1
            and not interaction.bash_commands):
        return "local_llm"

    return "claude"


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


def _parse_session_file(path: Path, cutoff: datetime) -> list[Interaction]:
    """Parse a JSONL session transcript into interactions."""
    interactions = []
    current_user_text = ""
    current_tools = []
    current_bash_cmds = []
    current_ts = ""
    current_session = ""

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

                elif msg_type == "assistant":
                    # Extract tool calls from assistant messages
                    content = msg.get("message", {}).get("content", [])
                    if isinstance(content, list):
                        for block in content:
                            if isinstance(block, dict) and block.get("type") == "tool_use":
                                tool_name = block.get("name", "")
                                current_tools.append(tool_name)
                                if tool_name == "Bash":
                                    cmd = block.get("input", {}).get("command", "")
                                    if cmd:
                                        current_bash_cmds.append(cmd)

        # Don't forget last interaction
        if current_user_text:
            interaction = Interaction(
                timestamp=current_ts,
                session_id=current_session,
                user_text=current_user_text,
                tool_calls=current_tools[:],
                bash_commands=current_bash_cmds[:],
                estimated_input_tokens=_estimate_tokens(current_user_text),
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
        if interaction.bucket == "deterministic":
            report.deterministic.append(interaction)
            pattern = _extract_deterministic_pattern(interaction)
            report.deterministic_patterns[pattern] += 1
        elif interaction.bucket == "local_llm":
            report.local_llm.append(interaction)
            pattern = _extract_local_llm_pattern(interaction)
            report.local_llm_patterns[pattern] += 1
        else:
            report.claude_required.append(interaction)

    # Try API costs
    report.api_cost_actual = _try_fetch_api_costs()

    return report


def _estimate_cost(interactions: list[Interaction], model: str = "default") -> float:
    """Estimate cost for a list of interactions."""
    total_input = sum(i.estimated_input_tokens for i in interactions)
    total_output = sum(i.estimated_output_tokens for i in interactions)
    # Rough output estimate: 2x input tokens for assistant responses
    if total_output == 0:
        total_output = total_input * 2
    cost = (total_input / 1_000_000) * COST_PER_1M_INPUT[model]
    cost += (total_output / 1_000_000) * COST_PER_1M_OUTPUT[model]
    return cost


def format_report(report: RetrospectiveReport) -> str:
    """Format the report as a human-readable string."""
    lines = []
    lines.append(f"=== LocalLLM Retrospective (last {report.days_analyzed} days) ===")
    lines.append("")
    lines.append(f"Sessions analyzed: {report.sessions_analyzed}")
    lines.append(f"Total interactions: {report.total_interactions}")

    if report.total_interactions == 0:
        lines.append("")
        lines.append("No interactions found. Make sure Claude Code session data exists at ~/.claude/projects/")
        return "\n".join(lines)

    n_det = len(report.deterministic)
    n_llm = len(report.local_llm)
    n_claude = len(report.claude_required)
    total = report.total_interactions

    cost_det = _estimate_cost(report.deterministic)
    cost_llm = _estimate_cost(report.local_llm)
    cost_claude = _estimate_cost(report.claude_required)

    lines.append("")
    lines.append("BUCKET BREAKDOWN:")
    lines.append(f"  Deterministic (Python scripts)    {n_det:>4}  ({n_det*100//total:>2}%)  ~${cost_det:.2f} estimated")
    lines.append(f"  Local LLM (Ollama/llama.cpp)      {n_llm:>4}  ({n_llm*100//total:>2}%)  ~${cost_llm:.2f} estimated")
    lines.append(f"  Claude-required                   {n_claude:>4}  ({n_claude*100//total:>2}%)  ~${cost_claude:.2f} estimated")

    if report.deterministic_patterns:
        lines.append("")
        lines.append("TOP DETERMINISTIC CANDIDATES:")
        for i, (pattern, count) in enumerate(report.deterministic_patterns.most_common(5), 1):
            lines.append(f"  {i}. {pattern:<40} — {count} occurrences")

    if report.local_llm_patterns:
        lines.append("")
        lines.append("TOP LOCAL LLM CANDIDATES:")
        for i, (pattern, count) in enumerate(report.local_llm_patterns.most_common(5), 1):
            lines.append(f"  {i}. {pattern:<40} — {count} occurrences")

    savings = cost_det + cost_llm
    lines.append("")
    lines.append(f"POTENTIAL MONTHLY SAVINGS: ${savings:.2f} ({savings*100/(cost_det+cost_llm+cost_claude):.0f}%)")
    lines.append(f"  → Automate deterministic: ${cost_det:.2f}")
    lines.append(f"  → Offload to local LLM:  ${cost_llm:.2f}")

    if report.api_cost_actual is not None:
        lines.append("")
        lines.append(f"API Usage (from Anthropic): ${report.api_cost_actual:.2f} actual")

    return "\n".join(lines)
