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
