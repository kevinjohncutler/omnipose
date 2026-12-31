
# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import sys, os, re
import subprocess
import warnings
from pathlib import Path

# Keep the docs configuration lightweight when running test-only builds.
MINIMAL_DOCS = os.environ.get("OMNIPOSE_DOCS_MINIMAL") == "1"
# Ensure autodoc can see re-exported members from submodules.
os.environ.setdefault("OMNIREFACTOR_DOCS_EXPORT_ALL", "1")
# Disable Numba JIT during doc builds—avoids compilation errors when
# Sphinx imports modules that use @njit functions.
# os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

# sys.path.insert(0, os.path.abspath('.'))

# Ensure imports work regardless of working directory by anchoring to conf.py location
conf_dir = os.path.dirname(__file__)
sys.path.insert(0, os.path.abspath(os.path.join(conf_dir, '..', 'src', 'omnipose')))
sys.path.insert(0, os.path.abspath(os.path.join(conf_dir, '..', 'src')))
sys.path.insert(0, os.path.abspath(os.path.join(conf_dir, '..')))

# Avoid docutils traverse deprecation warning crash in Sphinx 8 + myst-nb.
from docutils import nodes
def _traverse_no_warn(self, *args, **kwargs):
    return self.findall(*args, **kwargs)
nodes.Node.traverse = _traverse_no_warn

autodoc_mock_imports = []

# pygments
sys.path.append(os.path.abspath(os.path.join(conf_dir, "_pygments")))
pygments_style = 'style.CustomStyle'
pygments_dark_style = 'style.CustomStyle'

def _strip_all_for_autodoc() -> None:
    """Remove __all__ from omnipose packages so autodoc shows dynamic members."""
    import importlib

    packages = [
        "omnipose",
        "omnipose.cli",
        "omnipose.core",
        "omnipose.data",
        "omnipose.gpu",
        "omnipose.gui",
        "omnipose.io",
        "omnipose.kwargs",
        "omnipose.load",
        "omnipose.logger",
        "omnipose.metrics",
        "omnipose.models",
        "omnipose.networks",
        "omnipose.plot",
        "omnipose.transforms",
        "omnipose.utils",
    ]
    for name in packages:
        try:
            mod = importlib.import_module(name)
        except Exception:
            continue
        if hasattr(mod, "__all__"):
            try:
                delattr(mod, "__all__")
            except Exception:
                pass


def _expose_submodule_members(pkg_name: str) -> None:
    """Import submodules and re-export public members on the package."""
    import importlib
    import pkgutil
    import sys

    try:
        pkg = importlib.import_module(pkg_name)
    except Exception:
        return
    if not hasattr(pkg, "__path__"):
        return

    # First pass: expose submodule members on the package.
    # Skip attributes whose __module__ belongs to a DIFFERENT omnipose
    # subpackage — those are cross-package imports (e.g. data.eval imports
    # io.imread) that should NOT be documented under this package.
    for info in pkgutil.iter_modules(pkg.__path__):
        if info.name.startswith("_"):
            continue
        sub_name = f"{pkg_name}.{info.name}"
        try:
            sub = importlib.import_module(sub_name)
        except Exception:
            continue
        for name in dir(sub):
            if name.startswith("_"):
                continue
            try:
                obj = getattr(sub, name)
                orig_mod = getattr(obj, '__module__', '') or ''
                # Skip if it belongs to a different omnipose subpackage
                if (orig_mod.startswith('omnipose.')
                        and not orig_mod.startswith(pkg_name)):
                    continue
                setattr(pkg, name, obj)
            except Exception:
                continue

    # Second pass: rewrite __module__ ONLY for names imported in the
    # package's own imports.py (the ocdkit gateway). This prevents
    # transitive imports (e.g. data.eval importing io.imread) from
    # claiming ownership of functions that belong to another package.
    imports_name = f"{pkg_name}.imports"
    try:
        imports_mod = importlib.import_module(imports_name)
    except ImportError:
        imports_mod = None
    # Only rewrite __module__ for names from the package's own imports.py
    # or __init__.py — NOT for cross-package imports picked up by step 1.
    gateway_names = set()
    if imports_mod is not None:
        gateway_names.update(n for n in dir(imports_mod) if not n.startswith('_'))
    # Modules whose code lives in ocdkit.segmentation (omnipose.core.masks, ...): what they define belongs to this package
    for info in pkgutil.iter_modules(pkg.__path__):
        sub = sys.modules.get(f"{pkg_name}.{info.name}")
        if getattr(sub, "__name__", "").startswith("ocdkit.segmentation"):
            gateway_names.update(n for n, o in vars(sub).items()
                                 if not n.startswith("_") and getattr(o, "__module__", None) == sub.__name__)
    # Also check __init__.py source for direct ocdkit imports
    # (e.g. plot/__init__.py does "from ocdkit.plot import *")
    init_src = getattr(pkg, '__file__', '')
    if init_src and init_src.endswith('__init__.py'):
        try:
            with open(init_src) as f:
                for line in f:
                    if line.strip().startswith('from ocdkit') and 'import' in line:
                        if '*' in line:
                            # Star import — all ocdkit names in dir(pkg) with ocdkit __module__
                            for n in dir(pkg):
                                if n.startswith('_'):
                                    continue
                                o = getattr(pkg, n, None)
                                m = getattr(o, '__module__', '') or ''
                                if m.startswith('ocdkit') or m.startswith('ncolor'):
                                    gateway_names.add(n)
                        else:
                            # Named import — extract names after 'import'
                            parts = line.split('import', 1)[1].strip().rstrip('\n').split(',')
                            for p in parts:
                                name = p.strip().split(' as ')[-1].strip()
                                if name and not name.startswith('_'):
                                    gateway_names.add(name)
        except Exception:
            pass

    for name in gateway_names:
        obj = getattr(pkg, name, None)
        if obj is None:
            continue
        orig_mod = getattr(obj, '__module__', None)
        if isinstance(orig_mod, str) and (orig_mod.startswith('ocdkit') or orig_mod.startswith('ncolor')):
            try:
                obj.__module__ = pkg_name
            except (AttributeError, TypeError):
                pass


def _set_docs_all(pkg_name: str) -> None:
    """Set __all__ to functions/classes visible on this package.

    Includes both locally-defined members AND re-exports from ocdkit,
    so that autodoc documents the full public API.
    """
    import importlib
    import inspect

    try:
        pkg = importlib.import_module(pkg_name)
    except Exception:
        return

    allowed: list[str] = []
    for name in dir(pkg):
        if name.startswith("_"):
            continue
        try:
            obj = getattr(pkg, name)
        except Exception:
            continue
        # Skip MagicMock objects from autodoc_mock_imports
        obj_type = type(obj).__name__
        if 'Mock' in obj_type:
            continue
        if not (inspect.isfunction(obj) or inspect.isclass(obj)):
            continue
        mod = getattr(obj, "__module__", None)
        if not isinstance(mod, str):
            continue
        # Include objects from this package only.
        # ocdkit re-exports are handled by :imported-members: in automodule.
        if mod.startswith(pkg_name):
            allowed.append(name)
    if allowed:
        pkg.__all__ = sorted(set(allowed))


def _collect_public_members(pkg_name: str) -> tuple[list[str], list[str]]:
    """Return public (non-underscore) function/class names exposed on pkg_name."""
    import importlib
    import inspect

    try:
        pkg = importlib.import_module(pkg_name)
    except Exception:
        return ([], [])

    funcs = [
        name
        for name, obj in inspect.getmembers(pkg, inspect.isfunction)
        if not name.startswith("_")
    ]
    classes = [
        name
        for name, obj in inspect.getmembers(pkg, inspect.isclass)
        if not name.startswith("_")
    ]
    return (sorted(set(funcs)), sorted(set(classes)))


def setup(app):
    def _build_api_pages(_app):
        _strip_all_for_autodoc()

        docs_dir = Path(__file__).resolve().parent
        api_dir = docs_dir / "api"
        api_dir.mkdir(parents=True, exist_ok=True)
        src_root = docs_dir.parent / "src" / "omnipose"

        # Discover top-level packages automatically from the filesystem.
        packages = []
        for path in sorted(src_root.iterdir()):
            if not path.is_dir():
                continue
            if (path / "__init__.py").exists():
                packages.append(path.name)

        # Build API index with a toctree of discovered packages.
        index_lines = [
            "API Reference",
            "=============",
            "",
            ".. toctree::",
            "   :maxdepth: 2",
            "",
        ]
        for pkg in packages:
            index_lines.append(f"   omnipose.{pkg}")
        index_lines.append("")
        (api_dir / "index.rst").write_text("\n".join(index_lines))

        # Build per-package pages that expose flattened members.
        for pkg in packages:
            title = f"omnipose.{pkg}"
            pkg_lines = [
                title,
                "=" * len(title),
                "",
                f".. automodule:: omnipose.{pkg}",
                "   :members:",
                "   :imported-members:",
                "   :show-inheritance:",
                "   :undoc-members:",
                "",
            ]
            (api_dir / f"omnipose.{pkg}.rst").write_text("\n".join(pkg_lines))

        # Ensure package namespaces expose submodule members for autodoc.
        for pkg in packages:
            _expose_submodule_members(f"omnipose.{pkg}")
            _set_docs_all(f"omnipose.{pkg}")

        # Root module page.
        root_title = "omnipose"
        root_lines = [
            root_title,
            "=" * len(root_title),
            "",
            ".. automodule:: omnipose",
            "   :members:",
            "   :show-inheritance:",
            "   :undoc-members:",
            "",
        ]
        _set_docs_all("omnipose")
        root_funcs, root_classes = _collect_public_members("omnipose")
        if root_funcs or root_classes:
            root_lines.extend(["Members", "-------", ""])
            if root_funcs:
                root_lines.extend(["Functions", "^^^^^^^^^", ""])
                root_lines.extend([f"- :func:`omnipose.{name}`" for name in root_funcs])
                root_lines.append("")
            if root_classes:
                root_lines.extend(["Classes", "^^^^^^^", ""])
                root_lines.extend([f"- :class:`omnipose.{name}`" for name in root_classes])
                root_lines.append("")
        (api_dir / "omnipose.rst").write_text("\n".join(root_lines))

    app.connect("builder-inited", _build_api_pages)
    return None

    

# -- Project information -----------------------------------------------------
import datetime
current_year = datetime.datetime.now().year

# Set the copyright string
project = 'omnipose'
copyright = f'{current_year}, Kevin Cutler, University of Washington'
author = 'Kevin Cutler'

# The full version, including alpha/beta/rc tags
if MINIMAL_DOCS:
    release = "0"
    version = release
else:
    raw_release = os.popen('git describe --tags 2>/dev/null').read().strip()
    if raw_release:
        release = re.sub('^v', '', raw_release)
    else:
        release = "0"
    # The short X.Y version.
    version = release


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
# Dark mode toggle
# extensions = ['sphinx_rtd_dark_mode','nbsphinx']
# default_dark_mode = True
extensions = [
    'sphinx.ext.autodoc',  # include documentation from docstrings
    'sphinx.ext.intersphinx', # external links
    'sphinx.ext.mathjax', # LaTeX style math
    'sphinx.ext.viewcode', # view code links
    'sphinx.ext.napoleon', # for NumPy style docstrings
    'sphinx.ext.autosummary',  # autosummary directive
    'sphinx.ext.autosectionlabel',  # use :ref:`Heading` for any heading
    'sphinx_copybutton',
    'sphinx_design',
    'myst_nb',
    'sphinxarg.ext',
    # 'sphinxcontrib.autoprogram',
    # 'sphinxcontrib.programoutput',
    # 'sphinxcontrib.fulltoc'
]

# Avoid autodoc warnings for mocked module attributes.
autodoc_default_options = {
    "exclude-members": "nn",
}

if MINIMAL_DOCS:
    extensions = [ext for ext in extensions if ext != "sphinx.ext.autosummary"]
autosectionlabel_prefix_document = True
# source_suffix=['.rst','.md']

# nb_custom_formats = {
#     '.ipynb': ['nbformat.reads', {'as_version': 4}, True],
# }

# html_js_files = ["https://cdnjs.cloudflare.com/ajax/libs/require.js/2.3.4/require.min.js"] #plotly
html_js_files = [
    'custom.js',
    'path-segments.js',
]

nb_execution_mode = 'off'
render_figure_options = {'align':'center'}
nb_render_image_options = {'align':'center'}#,'width':'100%'}
nb_number_source_lines = True

# myst_enable_extensions = ["dollarmath", "amsmath"]
myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "html_image",
]

myst_heading_anchors = 2 # add anchors to all headings

master_doc = 'index'

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']


# Set the canonical URL for the latest version
html_baseurl = 'https://omnipose.readthedocs.io/'

# Configure HTML context for the canonical URL
html_context = {
    'canonical_url': html_baseurl
}

# Add the SEO template to your HTML templates
html_extra_path = ['_templates/seo.html']



# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = [
    'build',
    '_build',
    '**.ipynb_checkpoints',
    'links.rst',
    'sinebow.rst',
    '._*',
    '**/._*',
    '*-Copy*.ipynb',        # scratch notebook copies (root)
    '**/*-Copy*.ipynb',     # scratch notebook copies (subdirs)
    'Untitled*.ipynb',      # untitled scratch notebooks (root)
    '**/Untitled*.ipynb',   # untitled scratch notebooks (subdirs)
    'readme_full.rst',
    'notes/**',
    'affinity_ordering.md',
    'api/omnipose.rst', # auto-generated; linked from api/index.rst
    'examples/*-Copy*.ipynb',       # scratch example copies
    'examples/Untitled*.ipynb',     # untitled scratch examples
    'examples/benchmark_*.ipynb',   # benchmark notebooks
    'examples/gemini-*.ipynb',      # LLM experiment notebooks
    'examples/gpt-*.ipynb',         # LLM experiment notebooks
    'examples/mono_channel_bact-*.ipynb',  # bact variant copies
    'examples/mono_channel_bact_*.ipynb',  # bact variant copies
    'examples/mono_channel_3D_*.ipynb',    # 3D variant copies
    'examples/spacetime*.ipynb',    # spacetime notebooks
]
if MINIMAL_DOCS:
    exclude_patterns.extend(['api/**', 'readme_full.rst'])

# Exclude untracked docs sources so local scratch files are ignored by RTD.
def _git_tracked_paths(repo_root: Path):
    try:
        output = subprocess.check_output(["git", "ls-files", "-z"], cwd=repo_root)
    except Exception:
        return None
    tracked = set()
    for raw in output.decode().split("\0"):
        if raw:
            tracked.add(Path(raw))
    return tracked

docs_dir = Path(__file__).resolve().parent
repo_root = docs_dir.parent
tracked_paths = _git_tracked_paths(repo_root)
if tracked_paths:
    source_suffixes = {".rst", ".md", ".ipynb"}
    api_generated_dir = docs_dir / "api" / "api"
    api_dir = docs_dir / "api"
    for path in docs_dir.rglob("*"):
        if not path.is_file() or path.suffix not in source_suffixes:
            continue
        if api_generated_dir in path.parents:
            continue
        if api_dir in path.parents:
            # API pages are generated at build time and should not be excluded.
            continue
        rel_repo = path.relative_to(repo_root)
        if rel_repo not in tracked_paths:
            exclude_patterns.append(path.relative_to(docs_dir).as_posix())
rst_epilog =""
# Read link all targets from file
with open('links.rst') as f:
     rst_epilog += f.read()

# -- Options for HTML output -------------------------------------------------
# html_logo = '_static/favicon.ico'
# html_favicon = '_static/favicon.ico'
# html_logo = '_static/logo3.png'
html_logo = '_static/logo.png' 
html_favicon = '_static/icon.ico'


html_theme = 'furo'
# html_theme = 'default'
# html_theme = 'sinebow'

# html_theme = 'sphinx_rtd_theme'
# html_theme_path = ["_themes", ]
# html_theme = 'theme' # use the theme in subdir 'theme'
# html_theme_path = ['. /' # make sphinx search for themes in current dir

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']
# html_static_path = []


# furo
html_css_files = [
#     '/_static/sinebow.css',
    '/_static/custom.css',
    
    "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/fontawesome.min.css",
    "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/solid.min.css",
    "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/brands.min.css",
    # '/_static/hacks.css',


]


# from omnipose.plot import sinebow
# for simplicity, just copy the function here
import numpy as np
def sinebow(N,bg_color=[0,0,0,0], offset=0):
    """ Generate a color dictionary for use in visualizing N-colored labels. Background color 
    defaults to transparent black. 
    
    Parameters
    ----------
    N: int
        number of distinct colors to generate (excluding background)
        
    bg_color: ndarray, list, or tuple of length 4
        RGBA values specifying the background color at the front of the  dictionary.
    
    Returns
    --------------
    Dictionary with entries {int:RGBA array} to map integer labels to RGBA colors. 
    
    """
    colordict = {0:bg_color}
    for j in range(N): 
        k = j+offset
        angle = k*2*np.pi / (N) 
        r = ((np.cos(angle)+1)/2)
        g = ((np.cos(angle+2*np.pi/3)+1)/2)
        b = ((np.cos(angle+4*np.pi/3)+1)/2)
        colordict.update({j+1:[r,g,b,1]})
    return colordict


from matplotlib.colors import rgb2hex
N = 42
c = sinebow(N)
colors = [rgb2hex(c[i]) for i in range(1,N+1)]
colordict = {}
for i in range(N):
    colordict['sinebow'+'%0d'%i] = colors[i]

shared = {"color-problematic": "#818181",
          # "color-highlight-on-target":"#c8b600",
          # "color-background-hover":"#8f0ae5",
          "color-api-name": "#f0147a",
          "color-api-pre-name": "#8f0ae5",
        #   "pst-font-size-h5": "1.2rem",
#           --font-size--normal: 100%;
#   --font-size--small: 87.5%;
#   --font-size--small--2: 81.25%;
#   --font-size--small--3: 75%;
#   --font-size--small--4: 62.5%;
#             // API documentation
#   --color-api-background: var(--color-background-secondary);
#   --color-api-background-hover: var(--color-background-hover);
#   --color-api-overall: var(--color-foreground-secondary);
#   --color-api-name: var(--color-problematic);
#   --color-api-pre-name: var(--color-problematic);
#   --color-api-paren: var(--color-foreground-secondary);
#   --color-api-keyword: var(--color-foreground-primary);
#   --color-highlight-on-target: #ffffcc;



          # "color-api-paren":"#04a3d8",
          "color-api-keyword": "#04a3d8",

          #Highlighted text
          "color-highlight-on-target": "#0000", #only to suppress coloring when jumping to new page 
          # "color-link": "#888", # defaults to the brand color, that is fine
          "color-link--hover": "#f0147acc",
          "color-link-underline": "#0000",
          "color-link-underline--hover": "#0000",        
          # discovering a lot more by inspecting the css 
        #   "color-code-background": "#ff0000",      # not sure what this does 
        #   "color-code-foreground":"#0000ff", # text color saying "copied!"

            "color-toc-background": "#0000",
            "sd-color-shadow": "#0000",    
            # --color-toc-item-text--active, --color-toc-item-text
            "color-highlighted-background": "#0000", # search 
            "color-sidebar-item-background--current": "#0000", # do not keep it highlighted 
            
            "color-sidebar-search-background": '#0000',
            "color-sidebar-search-background--focus": '#0000',
        }

dark = {
        "h2-color": "#aaa",

        # "color-brand-primary": "#6322f9",
        # "color-brand-primary": "#c8b600",
        # "color-brand-primary": "#04d8a3",
        "color-brand-primary": "#666666",
        
        "color-brand-content": "#0de989",
        # "color-highlight-on-target":"#fe5130",

        
        "color-foreground-primary": "#ffffff", # for main text and headings
        "color-foreground-secondary": "#a0a0a0", # for secondary text
        "color-foreground-muted": "#818181", # for muted text
        "color-foreground-border": "#333", # for content borders

        "color-background-primary": "#111111", # for content
        "color-background-secondary": "#30303030", # for navigation + ToC, also the default for code block

        "mystnb-source-bg-color":"#30303030", # works when iv.cell div.cell_input, div.cell details.above-input>summary { has background-color none
        
        "color-background-hover": "#30303030", # for navigation-item hover
        "color-background-hover--transparent": "#0000",
        "color-card-background": "#30303030", # cards
        "color-background-border": "#333", # for UI borders
        "color-background-item": "#444", # foreground for "background" items (eg: copybutton)

        # Announcements
        "color-announcement-background": "#000000",
        "color-announcement-text": "#eee",

        # // Highlighted text (search)
        # --color-highlighted-background: #083563;

        # GUI Labels
        "color-guilabel-background": "#ff000080",
        "color-guilabel-border": "#00ff0080",

        # // API documentation
        # "color-api-keyword: var(--color-foreground-secondary);
        # "color-highlight-on-target: #333300;

        # Admonitions
        "color-admonition-background": "#181818",


        # "color-card-marginals-background": var(--color-background-hover);


        # "color-sidebar-link-text": "#fff", 
        # "color-sidebar-link-text--top-level": "#f0147a", #arrow?  defaults to primary brand 
        
        # "color-card-marginals-background": "red",
        # 'color-sidebar-link-text--top-level': '#0000',
        # 'text-color': '#0000',
        
        "color-sidebar-item-background": "#30303030", # maybe for readthedocs version
        "color-inline-code-background": "#30303030", # for inline code
        # --sd-color-shadow) coulduse this for shadow control

    }

light = {
        "h2-color": "#333",

        "color-brand-primary": "#000",
        
        "color-brand-content": "#0de989",
        # "color-highlight-on-target":"#fe5130",
        "color-problematic":"#ff4040",
        # "color-highlight-on-target":"#c8b600",
        # "color-background-hover":"#8f0ae5",
        "color-api-name":"#f0147a",
        "color-api-pre-name":"#8f0ae5",
        # "color-api-paren":"#04a3d8",
        "color-api-keyword":"#04a3d8",
        
        "color-foreground-primary": "black", # for main text and headings
        "color-foreground-secondary": "#5a5a5a", # for secondary text
        "color-foreground-muted": "#646464", # for muted text
        "color-foreground-border": "#ddd", # for content borders

        "color-background-primary": "#ffff", # for content
        "color-background-secondary": "#eeeeee99", # for navigation + ToC, 
        "color-background-hover": "#eeeeee99", # for navigation-item hover
        "color-background-hover--transparent": "#0000",
        "mystnb-source-bg-color":"#eeeeee99",     # code input 
        
        
        "color-card-background": "#eeeeee99", # cards
    
        "color-background-border": "#ddd", # for UI borders
        "color-background-item": "#ccc", # foreground for "background" items (eg: copybutton)


        # Announcements
        "color-announcement-background": "#000000dd",
        "color-announcement-text": "#eee",



    }

dark.update(colordict)
dark.update(shared)
light.update(colordict)
light.update(shared)


html_theme_options = {
    "sidebar_hide_name": True,
    "top_of_page_button": "edit",
    "dark_css_variables": dark,
    "light_css_variables": light,
    "footer_icons": [
            {
                "name": "GitHub",
                "url": "https://github.com/kevinjohncutler/omnipose",
                "html": "",
                "class": "fa-brands fa-github",
            },
        ],
        
}

js_vars = {
    "highlight_on_scroll": False,
}


# If true, '()' will be appended to :func: etc. cross-reference text.
add_function_parentheses = True


# Generate stub pages whenever ::autosummary directive encountered
# This way don't have to call sphinx-autogen manually
autosummary_generate = True

# One of 'class', 'both', or 'init'
# The 'both' concatenates class and __init__ docstring
# See: http://www.sphinx-doc.org/en/master/usage/extensions/autodoc.html
autoclass_content = 'both'

# Copybutton configuration
# See: https://sphinx-copybutton.readthedocs.io/en/latest/
copybutton_prompt_text = r'>>> |\.\.\. |\$ |In \[\d*\]: | {2,5}\.\.\.: | {5,8}: '
copybutton_prompt_is_regexp = True
copybutton_only_copy_prompt_lines = True
copybutton_remove_prompts = True



# The name of the Pygments (syntax highlighting) style to use.
# pygments_dark_style = "monokai"
# pygments_dark_style = "friendly_grayscale"

# pygments_style = 'custom'

# fix em dash being converted to double dash, straight to curly quotes, 
# and other headaches!
smartquotes = False

highlight_language = 'python'

# If true, "Created using Sphinx" is shown in the HTML footer. Default is True.
html_show_sphinx = False

 
autoapi_options = [
    'members',
    'undoc-members',
    'show-inheritance',
    'show-module-summary',
    'special-members',
    'imported-members',
]

html_sidebars = {
    "**": [
        "sidebar/brand.html",
        "sidebar/search.html",
        "sidebar/scroll-start.html",
        "sidebar/navigation.html",
        "sidebar/scroll-end.html",
        "sidebar/variant-selector.html",
        # "sidebar/ethical-ads.html",
        "ethicalads.html",
    ]
}
