"""CLI entry point for localllm."""

import asyncio
import json
import logging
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
@click.option("--demo", is_flag=True, help="Use synthetic demo data instead of real Claude sessions.")
@click.option("--anonymize", is_flag=True, help="Anonymize user prompts for client presentations.")
@click.option("--format", type=click.Choice(["text", "html"]), default="text", help="Output format.")
@click.option("--output", "-o", default=None, help="Save to file (defaults to stdout for text, demo.html for HTML).")
def retrospective(days: int, claude_dir: str | None, demo: bool, anonymize: bool, format: str, output: str | None):
    """Analyze Claude Code usage and show optimization opportunities."""
    if demo:
        from localllm.retrospective import generate_demo_data, anonymize_report
        report = generate_demo_data()
        if anonymize:
            report = anonymize_report(report)
    else:
        path = Path(claude_dir) if claude_dir else None
        report = analyze(claude_dir=path, days=days)
        if anonymize:
            from localllm.retrospective import anonymize_report
            report = anonymize_report(report)

    if format == "html":
        from localllm.retrospective import format_report_html
        content = format_report_html(report)
        if output is None:
            output = "localllm_report.html"
        Path(output).write_text(content)
        click.echo(f"✓ Report saved to {output}")
    else:
        content = format_report(report)
        if output:
            Path(output).write_text(content)
            click.echo(f"✓ Report saved to {output}")
        else:
            click.echo(content)


@cli.command()
@click.option("--port", default=8741, help="Port to run the monitor server on.")
@click.option("--no-open", is_flag=True, help="Don't open the browser automatically.")
@click.option("--backfill-days", default=90, help="Days of history to backfill on first run.")
@click.option("--daemon", is_flag=True, help="Run in background as a daemon.")
@click.option("--stop", is_flag=True, help="Stop a running daemon.")
@click.option("--status", is_flag=True, help="Show daemon status.")
def monitor(port: int, no_open: bool, backfill_days: int, daemon: bool, stop: bool, status: bool):
    """Launch the LocalLLM Monitor dashboard."""
    from localllm.monitor.server import run_monitor, stop_daemon, show_status

    if stop:
        stop_daemon()
        return

    if status:
        show_status()
        return

    run_monitor(
        port=port,
        open_browser=not no_open,
        backfill_days=backfill_days,
        daemon=daemon,
    )


@cli.command()
@click.option("--days", default=90, help="Days of history to reprocess.")
@click.confirmation_option(prompt="This will delete all existing events and reprocess from session files. Continue?")
def rebackfill(days: int):
    """Wipe monitor DB events and rebackfill with the v2 classifier + actual token data."""
    from localllm.monitor.store import Store
    from localllm.monitor.collector import SessionFileTailer

    store = Store()
    click.echo(f"Clearing existing events...")
    store.clear_events()
    click.echo(f"Backfilling {days} days with v2 classifier...")
    tailer = SessionFileTailer(store)
    tailer.backfill(days=days)

    # Show quick summary
    from datetime import datetime, timedelta
    now = datetime.now()
    start = (now - timedelta(days=days)).isoformat()
    summary = store.get_summary(start, now.isoformat())
    click.echo(f"Done. {summary['total_requests']} events ingested.")
    click.echo(f"  Total cost: ${summary['total_cost']:.2f}")
    for bucket, data in summary.get("buckets", {}).items():
        click.echo(f"  {bucket}: {data['count']} events, ${data['cost']:.2f}")
    store.close()


if __name__ == "__main__":
    cli()
