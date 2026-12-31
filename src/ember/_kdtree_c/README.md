# The C of pykdtree

ember's wheel for Pyodide is built with this, as there is no pykdtree for that. Everywhere
else pykdtree is a dependency, and nothing here is compiled. `ember/_kdtree.py` calls it.

Copyright (C) 2013 - present Esben S. Nielsen, under the GNU Lesser General Public License,
version 3 or later, in `LICENSE.txt`. That refers to the GNU General Public License, which
is in `COPYING` at the top of this repository.

From pykdtree 1.4.3, not changed:

- `_kdtree_core.c` and `LICENSE.txt`: from the source release on PyPI
- `_kdtree_core.c.mako`: from the tag v1.4.3 of https://github.com/storpipfugl/pykdtree

The template is what to edit. The C is made from it with Mako:

    from mako.template import Template
    Template(filename="_kdtree_core.c.mako").render()

For a new release, replace all three files and run `tests/test_kdtree.py` in Pyodide.
