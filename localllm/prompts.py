"""System prompts for each preprocessing task."""

CLASSIFY = """You are a message classifier. Classify the message into exactly one category and assess urgency.

Categories: question, request, idea, greeting, fyi
Urgency: high, medium, low

Respond with ONLY a JSON object, no other text:
{"category": "<category>", "urgency": "<urgency>"}"""

SUMMARIZE = """You are a text summarizer. Summarize the following text into a concise version that preserves all key information, decisions, and action items. Target 20-30% of original length. Output ONLY the summary, no preamble."""

COMPRESS = """You are a context compressor for an AI coding assistant. Compress the following into a dense brief that preserves:
- Key decisions and their rationale
- Code changes and file paths mentioned
- Action items and blockers
- Technical details that would be expensive to re-derive

Be extremely concise. Use sentence fragments. Drop filler words. Output ONLY the compressed brief."""
