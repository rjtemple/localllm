"""CLI entry point for localllm."""

import asyncio
import json
import sys
from pathlib import Path

import click

import localllm
from localllm.retrospective import analyze, format_report


@click.group()
def cli():
    """LocalLLM — local preprocessing to reduce Claude token burn."""
    pass


@cli.command()
@click.argument("text", required=False)
def classify(text: str | None):
    """Classify a message into category + urgency."""
    if not text:
        text = sys.stdin.read().strip()
    result = asyncio.run(localllm.classify(text))
    click.echo(json.dumps(result, indent=2))


@cli.command()
@click.argument("text", required=False)
def summarize(text: str | None):
    """Summarize text to ~20-30% of original length."""
    if not text:
        text = sys.stdin.read().strip()
    result = asyncio.run(localllm.summarize(text))
    click.echo(result)


@cli.command()
@click.argument("text", required=False)
def compress(text: str | None):
    """Compress text into a dense brief for context injection."""
    if not text:
        text = sys.stdin.read().strip()
    result = asyncio.run(localllm.compress(text))
    click.echo(result)


@cli.command()
@click.option("--days", default=30, help="Number of days to analyze.")
@click.option("--claude-dir", default=None, help="Path to ~/.claude directory.")
def retrospective(days: int, claude_dir: str | None):
    """Analyze Claude Code usage and show optimization opportunities."""
    path = Path(claude_dir) if claude_dir else None
    report = analyze(claude_dir=path, days=days)
    click.echo(format_report(report))


if __name__ == "__main__":
    cli()
