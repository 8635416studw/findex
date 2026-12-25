"""`python -m findex ...` does the same as the `findex` command.

The guard matters since lab 05: a "spawn" worker process imports the main
module again, and without the guard every worker would start the CLI too.
"""

from findex.cli import app

if __name__ == "__main__":
    app(prog_name="findex")
