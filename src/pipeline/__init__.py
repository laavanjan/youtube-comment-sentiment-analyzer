"""The continuous training pipeline (Phase 6). See docs/continuous_training.md.

Weekly: collect.py gathers new comments, label.py has Gemini label the ones the live model is
least sure about. Weekly check: retrain.py fine-tunes a new model when there are enough labels,
and promotes it only if it passes the rules in evaluate.py. monitor.py watches the live API,
and champion.py keeps track of which model version is live (with rollback).
"""
