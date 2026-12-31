"""Sphinx extension: keep the solver's defaults beside each expensive example.

sphinx-gallery reruns an example only when its script changes. The ``run_*.py``
examples set little but how long to march, so what they print and plot follows the
solver's defaults too, and a change to one of those leaves the script as it was.

``run_NAME.py.solver.json`` in ``docs/auto_examples`` holds the settings the output
of ``run_NAME.py`` was made with. A build that runs these examples, ``make
docs-full``, makes again the output of any whose settings are no longer the
defaults; a normal build leaves them all alone. ``tests/test_examples.py`` fails
while the two differ.
"""

import dataclasses
import hashlib
import json
import re
from pathlib import Path

import ember.implicit
import ember.solver


def solver_defaults(script):
    """Every setting `script` gets without asking of the solvers it makes.

    And those of their soft starts. Only its own solvers, so that a new default for one
    of them does not rerun the examples of the other.
    """
    text = script.read_text(encoding="utf-8")
    defaults = {}
    for prefix, kind in (
        ("", ember.solver.Solver),
        ("implicit_", ember.implicit.ImplicitSolver),
    ):
        if re.search(rf"\b{kind.__name__}\(", text):
            solver = kind(n_step=1)
            defaults[f"{prefix}solver"] = dataclasses.asdict(solver)
            defaults[f"{prefix}soft"] = dataclasses.asdict(solver.soft())
    return defaults


def record_path(made, script):
    """Where the settings behind the output of `script` in directory `made` are."""
    return Path(made) / f"{script.name}.solver.json"


def read_record(made, script):
    """The settings the output of `script` was made with, None if not recorded."""
    path = record_path(made, script)
    return json.loads(path.read_text()) if path.exists() else None


def _hash_path(made, script):
    return Path(made) / f"{script.name}.md5"


def drop_stale(made, scripts):
    """Forget the hash of each script run on other settings, so that it is rerun."""
    for script in scripts:
        if read_record(made, script) != solver_defaults(script):
            _hash_path(made, script).unlink(missing_ok=True)


def write_records(made, scripts):
    """Record the settings behind each script's output.

    Only where sphinx-gallery has left the hash of the script as it is now, which it
    does once the script has run through.
    """
    for script in scripts:
        path = _hash_path(made, script)
        now = hashlib.md5(script.read_text(encoding="utf-8").encode()).hexdigest()
        if path.exists() and path.read_text() == now:
            text = json.dumps(solver_defaults(script), indent=2) + "\n"
            record_path(made, script).write_text(text)


def _to_run(app):
    """The gallery's output directory, and the expensive examples this build runs."""
    conf = app.config.sphinx_gallery_conf
    src = Path(app.srcdir)
    scripts = sorted((src / conf["examples_dirs"]).resolve().glob("run_*.py"))
    pattern = conf["filename_pattern"]
    return src / conf["gallery_dirs"], [s for s in scripts if re.search(pattern, str(s))]


def setup(app):
    # Either side of sphinx-gallery running the examples, at the default priority 500
    app.connect("builder-inited", lambda app: drop_stale(*_to_run(app)), priority=400)
    app.connect("builder-inited", lambda app: write_records(*_to_run(app)), priority=600)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
