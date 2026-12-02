---
name: optopro-install
description: Install the optopro library (fNIRS and EEG analysis for OptoHive recordings) and check that it works. Use for "install optopro", "set up optopro", "optopro is not found", ModuleNotFoundError for optopro, or before any optopro work on a machine where `import optopro` fails.
---

# Install optopro

Needs Python 3.11 or newer. Take the first step that works, then run the check.

## 1. Is it there already?

```bash
python -c "import optopro; print(optopro.__version__)"
```

If this prints a version, stop: nothing to install.

## 2. From PyPI

```bash
python --version                  # 3.11 or newer; else see step 3 with a newer python
python -m pip install optopro
```

Install into the environment the user already works in (an active venv or conda
environment). It leaves the packages there alone: it needs only lowest versions.

If pip refuses because the system Python is "externally managed", or there is no
environment yet, make one first, next to the project, not inside it:

```bash
python3 -m venv ../venv
source ../venv/bin/activate            # Windows: ..\venv\Scripts\Activate.ps1
python -m pip install optopro
```

## 3. From the repository, if PyPI fails

When `pip install optopro` finds no such package or version, or the user wants the
tutorials and the test data (they are only in the repository):

```bash
git clone https://github.com/optohive/optopro.git
cd optopro
python3 -m venv ../venv                # skip if an environment is active already
source ../venv/bin/activate            # Windows: ..\venv\Scripts\Activate.ps1
python -m pip install -e .             # the tests included
```

Without git: `python -m pip install
https://github.com/optohive/optopro/archive/refs/heads/main.zip`.

## 4. Check

```bash
python -c "import optopro; print('optopro is ready')"
```

In a clone, also `cd tests; pytest -m "not slow"` (about 20 s).

## When it fails

- **Python older than 3.11:** install a newer one (python.org, `brew install python@3.12`,
  `conda create -n optopro python=3.12`), and make the venv with it.
- **`python` not found:** try `python3` (macOS, Linux) or `py` (Windows).
- **Activate.ps1 is blocked (Windows):** `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
- **A notebook cannot import it:** the notebook's kernel is another environment; pick the
  venv as kernel, and `python -m pip install ipykernel` in it if it is not listed.
- **The Monte Carlo simulation** (`extras.sensitivity`) needs a GPU (OpenCL); nothing else
  does.
- More, step by step from a blank machine: `SETUP.md` in the repository.

Tell the user which step worked, which environment it went into, and how to activate it.
