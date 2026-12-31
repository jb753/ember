"""Save the figures of the examples as SVG, with filled contours as images inside them.

Text, axes and lines are then sharp at any size. Drawn as shapes, neighbouring contours
do not quite meet, and pale lines show between them and along the edges of blocks. A
line of many points is an image too, as it would otherwise make most of a file.

Used by name in ``sphinx_gallery_conf`` of ``conf.py``.
"""

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.collections import QuadMesh
from matplotlib.contour import ContourSet
from matplotlib.lines import Line2D
from sphinx_gallery.scrapers import matplotlib_scraper

DPI = 200  # Of the images
N_POINT = 2000  # Most in a line that is kept as one


def _is_dense(artist):
    if isinstance(artist, Line2D):
        return len(artist.get_xdata()) > N_POINT
    return isinstance(artist, QuadMesh) or (isinstance(artist, ContourSet) and artist.filled)


def scraper(block, block_vars, gallery_conf):
    """Save the open figures, as sphinx-gallery's own scraper does but for the format."""
    for number in plt.get_fignums():
        for ax in plt.figure(number).axes:
            for artist in ax.get_children():
                if _is_dense(artist):
                    artist.set_rasterized(True)
    # No date or random names, so that a figure that has not changed is the same file
    with matplotlib.rc_context({"svg.hashsalt": "ember"}):
        return matplotlib_scraper(
            block, block_vars, gallery_conf, format="svg", dpi=DPI, metadata={"Date": None}
        )
