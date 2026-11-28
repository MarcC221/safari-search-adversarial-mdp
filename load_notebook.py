"""Give the scripts (demo, experiments, tests) the notebook's own functions.

load() runs the code cells of safari_search.ipynb, in order, and returns everything they define.
The settings cell runs first; any numbers passed in `overrides` then replace the notebook's values,
so a command-line flag changes the world exactly like editing the settings cell would.
Nothing is shown while loading: no plots pop up and the demo window is not opened.
"""
import contextlib
import io
import json
import os

NOTEBOOK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "safari_search.ipynb")


def load(overrides=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(NOTEBOOK, encoding="utf-8") as f:
        cells = ["".join(c["source"]) for c in json.load(f)["cells"] if c["cell_type"] == "code"]
    cells = [code for code in cells if "_demo.run(" not in code]

    nb = {"__name__": "safari"}
    show = plt.show
    plt.show = lambda *args, **kwargs: None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(cells[0], nb)
            nb.update(overrides or {})
            for code in cells[1:]:
                exec(code, nb)
    finally:
        plt.show = show
        plt.close("all")
    return nb
