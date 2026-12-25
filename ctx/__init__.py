"""Plumbing that the chapters share.

The notebooks build every *idea* by hand. This package holds only what would be the same
boilerplate in each of them: load a model, call it, load a dataset, save a measured number.
"""

from ctx.llm import LLM, Reply, get_llm, parse_tool_calls
from ctx.results import record, load_results

__all__ = ["LLM", "Reply", "get_llm", "parse_tool_calls", "record", "load_results"]
