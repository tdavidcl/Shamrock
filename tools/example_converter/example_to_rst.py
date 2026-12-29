"""
Run one example script and turn it into a Sphinx page.

    python example_to_rst.py --root <sphinx source dir> --py <example.py> [-v]

The script is split into cells at the "# %%" (or "####...") markers. The comment
following a marker is RST text, the rest of the cell is code. The cells are run in
order, and the page shows their figures, animations and printed output.

For <examples>/sph/run_x.py this writes, in <root>/_as_gen/sph/ :

    run_x.rst     the page
    run_x.json    title, intro, thumbnail, run time and memory use
    run_x.py      the script, for download
    images/       the figures, named after the example

No file is shared between examples, so they can be converted on different machines
and the folders merged afterwards. This tool does not need Sphinx.
"""

import argparse
import ast
import contextlib
import ctypes
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import types
import warnings
from pathlib import Path
from textwrap import indent

CELL_MARKER = re.compile(r"# ?%%(.*)|#{20,}\s*$")
CONFIG_COMMENT = re.compile(r"# sphinx_gallery_\w+ *=")
THUMBNAIL_NUMBER = re.compile(r"^# sphinx_gallery_thumbnail_number *= *(\d+)", re.MULTILINE)
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")

libc = ctypes.CDLL(None)


# --- Reading the script -------------------------------------------------------


def split_cells(source):
    """Return the module docstring and the list of cells (text, code, line of the code)."""
    tree = ast.parse(source)
    docstring = ast.get_docstring(tree)
    first_line = tree.body[0].end_lineno if docstring else 0

    cells = [([], [], first_line + 1)]
    in_text = False
    for number, line in enumerate(source.splitlines()[first_line:], first_line + 1):
        text, code, _ = cells[-1]
        is_underline = in_text and text and line.startswith("####")
        if (marker := CELL_MARKER.match(line)) and not is_underline:
            if "[markdown]" in (marker[1] or ""):
                raise SystemExit(f"line {number}: Markdown cells are not supported yet")
            cells.append(([], [], number + 1))
            in_text = True
        elif in_text and line.startswith("#"):
            if not CONFIG_COMMENT.match(line):
                text.append(re.sub("^# ?", "", line))
            cells[-1] = (text, code, number + 1)
        else:
            in_text = False
            code.append("" if CONFIG_COMMENT.match(line) else line)

    return docstring, [("\n".join(text), "\n".join(code), line) for text, code, line in cells]


def title_and_intro(docstring):
    """Return the title and the first paragraph of the docstring."""
    title, _, body = docstring.partition("\n")
    paragraphs = re.split(r"\n\s*\n", re.sub(r"^\W+\n", "", body + "\n").strip())
    return title, " ".join(paragraphs[0].split())


# --- Running the cells --------------------------------------------------------


@contextlib.contextmanager
def capture_output(live):
    """
    Capture all the output of the process, and also show it in the terminal if live.

    This works on the file descriptors because compiled code does not go through
    sys.stdout. The copy is made by a separate "tee" process since a Python thread
    would be stuck whenever compiled code holds the GIL.
    """
    captured = []
    with tempfile.NamedTemporaryFile("r", errors="replace") as log:
        saved = os.dup(1), os.dup(2)
        tee = subprocess.Popen(
            ["tee", log.name],
            stdin=subprocess.PIPE,
            stdout=saved[0] if live else subprocess.DEVNULL,
        )
        os.dup2(tee.stdin.fileno(), 1)
        os.dup2(tee.stdin.fileno(), 2)
        tee.stdin.close()
        try:
            yield captured
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            libc.fflush(None)
            for fd, original in enumerate(saved, 1):
                os.dup2(original, fd)
                os.close(original)
            try:
                tee.wait(timeout=10)
            except subprocess.TimeoutExpired:  # a child of the script still holds the pipe
                tee.kill()
            captured.append(ANSI_ESCAPE.sub("", log.read()))


def use_line_buffering():
    """Show the output line by line, and keep the Python and C output in order."""
    sys.stdout.reconfigure(line_buffering=True)
    with contextlib.suppress(ValueError):  # the C symbol has another name outside Linux
        line_buffered = 1
        libc.setvbuf(ctypes.c_void_p.in_dll(libc, "stdout"), None, line_buffered, 0)


def run_code(code, line, script, namespace):
    """Run a cell, and return the value of its last line if it is an expression."""
    tree = ast.parse("\n" * (line - 1) + code, script)
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    exec(compile(tree, script, "exec", dont_inherit=True), namespace)  # noqa: S102
    if last:
        expression = ast.Expression(last.value)
        return eval(compile(expression, script, "eval", dont_inherit=True), namespace)
    return None


def show_value(value):
    """Return the HTML form of a value if it has one, otherwise print it."""
    if value is None:
        return None
    if hasattr(value, "_repr_html_") and (html := value._repr_html_()):
        return html
    print(repr(value))
    return None


def save_figures(namespace, images, stem, first_number):
    """Save and close the open figures. Return the names of the files to show."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import Animation

    animations = {v._fig: v for v in list(namespace.values()) if isinstance(v, Animation)}
    names = []
    for number, figure in enumerate(map(plt.figure, plt.get_fignums()), first_number):
        path = images / f"sphx_glr_{stem}_{number:03}.png"
        figure.savefig(path)  # for an animation, this is only used as a thumbnail
        if figure in animations:
            path = path.with_suffix(".mp4")
            animations[figure].save(path)
        names.append(path.name)
    plt.close("all")
    return names


def print_error(error, script):
    """Print the traceback, without the part that belongs to this tool."""
    trace = error.__traceback__
    while trace and trace.tb_frame.f_code.co_filename != script:
        trace = trace.tb_next
    traceback.print_exception(type(error), error, trace)


def run_cells(cells, script, images, live):
    """
    Run the cells in order, and stop at the first error.

    Return one dict(images, output, html) per cell that ran, and whether all succeeded.
    """
    os.environ["MPLBACKEND"] = "agg"
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
    os.chdir(script.parent)
    sys.path[0] = str(script.parent)
    sys.argv = [str(script)]
    module = sys.modules["__main__"] = types.ModuleType("__main__")
    module.__file__ = str(script)
    use_line_buffering()

    results, figure_count = [], 0
    for _, code, line in cells:
        result = {"images": [], "output": "", "html": None}
        success = True
        with capture_output(live) as captured:
            try:
                value = run_code(code, line, str(script), module.__dict__)
                result["html"] = show_value(value)
                if "matplotlib" in sys.modules:
                    result["images"] = save_figures(
                        module.__dict__, images, script.stem, figure_count + 1
                    )
            except (Exception, SystemExit) as error:  # noqa: BLE001
                print_error(error, str(script))
                success = False
        result["output"] = captured[0]
        figure_count += len(result["images"])
        results.append(result)
        if not success:
            if not live:
                print(result["output"], file=sys.stderr)
            return results, False
    return results, True


# --- Writing the page ---------------------------------------------------------


def directive(name, argument="", content="", **options):
    """Return the RST source of a directive."""
    lines = [f".. {name}:: {argument}".rstrip()]
    lines += [
        f"   :{key.rstrip('_').replace('_', '-')}: {value}".rstrip()
        for key, value in options.items()
    ]
    return "\n".join(lines) + "\n\n" + (indent(content, "   ") + "\n\n" if content else "")


def render_cell(text, code, line, result):
    """Return the RST source of a cell. The result is None if it did not run."""
    rst = text + "\n\n"
    if code.strip():
        blank_lines = len(code) - len(code.lstrip("\n"))
        rst += directive("code-block", "python", code.strip("\n"), lineno_start=line + blank_lines)
    if result is None:
        return rst
    for name in result["images"]:
        if name.endswith(".mp4"):
            rst += directive("video", f"images/{name}", autoplay="", loop="", width="100%")
        else:
            rst += directive("image", f"images/{name}")
    if result["output"].strip():
        output = result["output"].strip("\n")
        rst += directive("code-block", "none", output, class_="example-output")
    if result["html"]:
        rst += directive("raw", "html", result["html"])
    return rst


def peak_memory_mb():
    """Peak memory of the process, including what compiled code allocated."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024**2 if sys.platform == "darwin" else 1024)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, required=True, help="Sphinx source directory")
    parser.add_argument("--py", type=Path, required=True, help="example to convert")
    parser.add_argument(
        "--examples", type=Path, help="top of the examples tree (default: <root>/../examples)"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="show the output live")
    parser.add_argument("--no-run", action="store_true", help="write the page without running")
    args = parser.parse_args()

    script = args.py.resolve()
    examples = (args.examples or args.root / ".." / "examples").resolve()
    if not script.is_relative_to(examples):
        parser.error(f"{script} is not in {examples}, see --examples")

    source = script.read_text()
    docstring, cells = split_cells(source)
    docstring = docstring or f"{script.stem}\n{'=' * len(script.stem)}"

    folder = args.root.resolve() / "_as_gen" / script.parent.relative_to(examples)
    images = folder / "images"
    images.mkdir(parents=True, exist_ok=True)
    for old_image in images.glob(f"sphx_glr_{script.stem}_???.*"):
        old_image.unlink()

    results, success, run_time, memory = [], True, None, None
    if not args.no_run:
        start = time.perf_counter()
        results, success = run_cells(cells, script, images, args.verbose)
        run_time, memory = time.perf_counter() - start, peak_memory_mb()

    rst = docstring + "\n\n"
    for i, cell in enumerate(cells):
        rst += render_cell(*cell, results[i] if i < len(results) else None)
    if run_time is not None:
        rst += f"**Run time:** {run_time:.1f} s, **peak memory:** {memory:.0f} MB\n\n"
    rst += f":download:`Download {script.name} <{script.name}>`\n"

    title, intro = title_and_intro(docstring)
    number = int((THUMBNAIL_NUMBER.search(source) or [0, 1])[1])
    thumbnail = f"sphx_glr_{script.stem}_{number:03}.png"
    info = {
        "title": title,
        "intro": intro,
        "thumbnail": f"images/{thumbnail}" if (images / thumbnail).exists() else None,
        "run_time_s": run_time,
        "peak_memory_mb": memory,
    }

    page = folder / f"{script.stem}.rst"
    page.write_text(rst)
    page.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    shutil.copyfile(script, folder / script.name)
    print(f"{'Wrote' if success else 'Example failed, wrote'} {page}")
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
