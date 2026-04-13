"""
app/main.py
===========
Entry point. Responsible for exactly one thing:
bootstrapping the pipeline and starting the run loop.

Rules:
- NO business logic here
- NO imports of logic, monitoring, or database modules
- Fails loudly if dependencies are missing (import-time errors are intentional)
"""

from app.core.pipeline import Pipeline


def main() -> None:
    """Initialise and run the attendance pipeline."""
    pipeline = Pipeline()
    pipeline.run()


if __name__ == "__main__":
    main()