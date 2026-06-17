"""
Minimal setup for installing the sequential_unlearning package in editable mode.

Usage:
    pip install -e .
"""

from setuptools import setup, find_packages

setup(
    name="sequential_unlearning",
    version="0.1.0",
    description="A modular PyTorch framework for sequential machine unlearning.",
    author="Ayan Sarkar",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0",
        "torchvision",
        "scikit-learn",
        "matplotlib",
        "numpy",
        "pyyaml",
        "wandb",
        "tqdm",
    ],
)
