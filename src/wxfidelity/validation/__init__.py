"""Parity checks: compare tables written by this package with stored results of the paper."""
from .parity import compare_csv, compare_json, compare_tree

__all__ = ["compare_csv", "compare_json", "compare_tree"]
