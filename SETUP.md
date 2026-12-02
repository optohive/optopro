# Setting up the OptoPro library from scratch

> Reading this in VS Code? Press **`Cmd+Shift+V`** (macOS) or **`Ctrl+Shift+V`**
> (Windows/Linux) for the formatted view.

Everything needed to get the library and its tutorials running on a machine that has
nothing installed yet: VS Code, Python, Git, the code, and an environment with the
packages. **It is written for people with no coding experience**: every step
says what to click or type, and why.

> **Read the [README](README.md) first.** It explains what the library does, how the
> pipeline works and which tutorial to start with; this file only covers installing it.
> Before cloning, the README is on the repository's GitHub page. Since this guide starts
> from a blank machine, skip any step you have already done: if VS Code, Python or Git
> are installed, go straight to the next step. If you are used to Python and Git, the
> README's "Install" is all you need.

> **License:** BSD 3-Clause, see [LICENSE](LICENSE). The repository is public: cloning
> it needs no GitHub account.

Budget about **30 minutes** and **~1.5 GB** of disk.

---

## What is in the repository

```
README.md                     what the library does, and how to use it
SETUP.md                      this file
STATISTICS.md                 the statistics: which test, its formula, step by step
EXTRAS.md                     the optional motion methods, tCCA and BLISSARD
AGENTS.md                     for coding agents: the code's layout and conventions
                              (CLAUDE.md links to it)
LICENSE                       the license (BSD 3-Clause)
THIRD_PARTY_NOTICES.md        the licenses of code adapted from other projects
CHANGELOG.md                  what changed in each release
CITATION.cff                  how to cite the library
pyproject.toml                the library's name, version and the packages it needs
optopro/                      the library (fNIRSPro, EEGPro, GroupPro, ...), installed in step 4
tutorial/
  tutorial_fNIRSPro.ipynb     the tutorial: the whole fNIRS pipeline with fNIRSPro
  tutorial_EEGPro.ipynb       EEG: the EEGPro pipeline, on public test data
  tutorial_Statistics.ipynb   statistics: one recording, two recordings, a small group
tests/                        automatic tests (for developers; GitHub runs them on every push)
data/
  fNIRS/
    finger_tapping_1.snirf    finger tapping, one person (see the README there)
  EEG/
    S001R01.edf, S001R02.edf  public EEG recordings: eyes open, eyes closed
```

The notebooks read the data by a **relative** path, so as long as the cloned folder
stays intact they run wherever you put it — nothing to edit. The library itself is
installed once (step 4) and can then be imported from anywhere.

---

## 1. Install VS Code

Download it from <https://code.visualstudio.com/> and install as normal.

Then open VS Code and install two extensions (left sidebar → Extensions, the four-squares
icon, or `Ctrl/Cmd+Shift+X`):

| Extension | Publisher | What it does |
|---|---|---|
| **Python** | Microsoft | interpreter selection, environments |
| **Jupyter** | Microsoft | runs `.ipynb` notebooks inside VS Code |

Installing **Python** usually pulls in **Jupyter** automatically — check that both are
listed before moving on.

---

## 2. Install Python

The library needs **Python 3.11 or newer**.

- **macOS and Windows** — the installer from <https://www.python.org/downloads/>. On
  Windows, tick **Add python.exe to PATH** on its first screen.
- **Linux** — usually there already; otherwise `sudo apt install python3 python3-venv`
  (or your distro's equivalent)

Check it worked, in a new terminal (on Windows, type `python` instead of `python3`, here
and below):

```bash
python3 --version
```

**Already have Python, Anaconda or Miniconda?** That works too: skip this step.

---

## 3. Get the code

### Install Git

- **macOS** — it comes with the Xcode command-line tools: run `git --version` in a
  terminal and accept the offer to install them, or `brew install git`
- **Windows** — <https://git-scm.com/download/win>; the installer's defaults are fine
- **Linux** — `sudo apt install git` (or your distro's equivalent)

### Clone the repository

**The easy way, in VS Code:** open the command palette (`Cmd/Ctrl+Shift+P`), run
**Git: Clone**, paste the address below and pick a folder to put it in. Then open the
cloned folder when VS Code offers to.

```
https://github.com/optohive/optopro.git
```

**Or in a terminal**, from the folder you want it in:

```bash
git clone https://github.com/optohive/optopro.git
cd optopro
```

---

## 4. Create the environment

An environment keeps this project's packages separate from everything else on the
machine, so nothing installed here can break another project, and nothing else can break
this one. Removing it is one command. **Always install the library into one**, never into
your base Python.

In a terminal, go into the cloned folder, make the environment next to it, and install
the library into it:

```bash
# macOS / Linux
cd optopro
python3 -m venv ../venv
source ../venv/bin/activate
python -m pip install -e .
```

```powershell
# Windows (PowerShell)
cd optopro
python -m venv ..\venv
..\venv\Scripts\Activate.ps1
python -m pip install -e .
```

That is the whole installation: it installs the library, `optopro`, and with it
everything it needs: MNE (EEG), numpy, pandas, xarray, matplotlib, pyvista, trimesh and
the rest. Go and make a coffee.

Your prompt now starts with `(venv)`. Run the `source` (or `Activate.ps1`) line again in
every new terminal before running anything for this project.

* The environment goes **next to** the cloned folder (`../venv`), not inside it, so the
  repository only ever holds the library's own files.
* The library is installed **editable** (`-e .`): from the cloned folder rather than
  copied, so Python uses the code in the clone directly. A later `git pull` updates it
  without installing again, and any notebook, in any folder, can `import optopro`.
* **Without the clone**, the library alone: `python -m pip install optopro`, into an environment
  made the same way. That is the latest release from PyPI, not the newest code here, and it
  brings neither the tutorials nor their data (both are in the repository), so for those, clone.
* To start over: delete the folder `venv`, then create it again.
* **With conda** it is the same, only the environment is made differently:
  `conda create -n optopro python=3.12`, `conda activate optopro`, then
  `python -m pip install -e .`.

> **Windows note:** if PowerShell refuses `Activate.ps1` with a script-execution error,
> run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try again.

**Three of the packages it installs are there for one task each:**

| Package | Needed by |
|---|---|
| `rtree` | trimesh's spatial lookup, when projecting channels onto the cortex (brain maps) |
| `nest_asyncio` | PyVista's scene export, which starts a small server in the background |
| `scikit-learn` | MNE's detection of bad EEG channels |

---

## 5. Check the installation

With the environment active:

```bash
python -c "import optopro; print('optopro is ready')"
```

If that prints `optopro is ready`, everything is in place. If not, see
Troubleshooting at the end.

---

## 6. Run the notebooks

1. Open the cloned folder in VS Code: **File → Open Folder**, pick
   `optopro`.
2. Open `tutorial/tutorial_fNIRSPro.ipynb` first. Then `tutorial_EEGPro.ipynb` for EEG,
   and `tutorial_Statistics.ipynb` for the statistics.
3. Top right of the notebook, click **Select Kernel** → **Python Environments** → the one
   you installed the library into: `venv` (VS Code may list it under its path, next to the
   cloned folder), or the name of your conda environment. Getting this
   wrong is the single most common cause of `ModuleNotFoundError` later, so check it
   before running anything.
4. Click **Run All**.

**What to expect on the first run:**

- The first brain map downloads the ICBM152 head model (**15 MB**, 150 MB unpacked), cached afterwards in
  `~/Library/Caches/cedalion` (macOS) or `%LOCALAPPDATA%\cedalion` (Windows). Only the
  first run pays for this.
- The GLM fit takes about **2 minutes** — it fits every channel separately with an
  autocorrelation-corrected model. `tutorial_fNIRSPro.ipynb` runs in a few minutes once
  the head model is cached; the other tutorials say at the top how long they take.

The brain maps are rendered to images, so they stay in the notebook after saving and
show without a running kernel.

---

## Staying up to date

The library changes over time. To get the newest version, in the cloned folder:

```bash
git pull
```

or in VS Code: the **Source Control** view (`Ctrl/Cmd+Shift+G`) → **⋯** → **Pull**.
Then **restart the kernel** of any open notebook (the ↻ button), so it loads the new code.

If you have edited a tutorial yourself, `git pull` may refuse, to protect your changes.
Keep your own analyses in notebooks of your own next to the tutorials (for example a copy
under a new name), and the tutorials update cleanly. To throw away your edits to a
tutorial and take the latest version: `git checkout -- <notebook>`.

No reinstalling: the library was installed from the clone (step 4), so the pull is
enough. Only when an update changes `pyproject.toml`, the packages the library needs
(`git pull` names the files it changed), update the environment, in the cloned folder:
`python -m pip install -e .`.

---

## Without Python: the app in Docker

Instead of steps 1, 2 and 4, install [Docker Desktop](https://www.docker.com/products/docker-desktop/)
(macOS, Windows, Linux alike); then, in the cloned folder:

```bash
docker compose up
```

and open <http://127.0.0.1:8501>. The first start builds the image and downloads the standard head
(a few minutes, needs internet; the head is kept in a Docker volume afterwards). Stop with `Ctrl+C`.

- **Sidebar:** a switch at the top, *Measurements* or *Groups*, shows one list and opens one
  of it. Add `.snirf` measurements, click one to show it, the bin to delete one you
  added. The app opens on the example, `finger_tapping_1`, on right-hand tapping and its clearest
  channel (SL16DL12); it changes as any measurement does. *Groups*: the groups you make (none
  at first: the page says how), and *New group* (a name, two measurements at least,
  and its steps: a copy of a branch's; the bin deletes one, its measurements stay). A group runs
  its own steps alike on every measurement, each with its own age, on the tasks they all have,
  and leaves the measurements' branches as they are; *Group settings* shows them, and takes them
  anew from a branch: each one's block average and
  their mean at a channel, and the group's test of every channel. *Compare groups* adds others,
  run with the same steps, as branches are compared: a mean curve each, and each group against
  this one (Welch's t-test). A step at amp, *crop*, keeps a stretch of the recording (added
  first; what it leaves out is shaded, "cropped"). The branches (click one to edit it, ✕ to
  delete it);
  for the branch you edit, the measurement's age and task blocks (shared by every branch) and
  its steps, under the stage each changes (a filter at every stage); the (?) beside a step or
  setting says what it does and which function (optopro's, cedalion's) does it. Branch A starts
  as the processing of `tutorial_fNIRSPro` (the quality checks, the filter `suggest_filter` gives,
  SCR and the GLM) with TDDR after the checks (`app/start_settings.json`); a new upload opens on a
  branch with these steps. *Apply* runs the
  branch again from its first changed step (another age: all of it); *Branch from* puts the changes in a new branch instead.
- **Top panel:** the measurement shown (its name above the view); the view: *amp*, *od*, *conc* (a curve per branch over the
  unprocessed recording), *brain* (a head per branch, painted with a task's activation), *blocks*
  (the block averages on one plot, with each one's t-value and how it was tested); the branches
  to compare; the channel, or a brain region (the mean of its long channels, outlined on the
  heads). A status line below says what is being computed.
- **Bottom panel:** the steps of the branch you edit, and what optopro noted while running them.
  A failing step stops only its branch, and says why.
- **Saved:** in `app_data/` in the clone (never in git), back on the next start: the
  measurements, the settings, and every slow step's result, such as the GLM and SCR
  (`app_data/results/`, a folder per measurement, about 64 MB a result, with a GLM about 130;
  a quick step is computed again), so a change runs only from the changed step on, and a view or
  measurement opened again reads its results back. Each branch and group keeps what it uses now:
  computed anew, its old results are replaced, and deleted with it. A new version of optopro
  computes them anew.
  Delete the folder `results` to free the space. Rebuilding the image keeps `app_data/`: to start
  again from branch A as it starts, delete `app_data/settings.json`.
- **Ready at once:** as the app starts, it computes the example meanwhile (its branches, with
  their views, the GLM included), so it opens, and its views switch, without waiting. From
  nothing (a new version of optopro, or `app_data/` deleted) this takes about 20 s; later starts
  read the GLM back from `app_data/results/`.

The image installs the library from the clone (`pip install -e .`), so it runs the code of the
branch you are on, your changes included. After a change to `pyproject.toml` or the `Dockerfile`,
rebuild: `docker compose up --build`.

---

## Using your own recording

Point the settings cell at your own files:

```python
DATA_DIR   = Path("my_data")              # relative to this notebook
SNIRF_FILE = DATA_DIR / "my_recording.snirf"
```

Two things are specific to *this* experiment and will need changing for another one:
`TASK_BLOCKS`, in the settings cell, which names the conditions treated as "doing
something" rather than rest, and the task and channel names in the later cells. If your
blocks are not in the SNIRF file, see *Your own recordings* in the README for how to make
`rec.stim`. For the Monte Carlo weights, `head_sensitivity` simulates your cap the first
time: minutes on a GPU, see the tutorial.

---

## Troubleshooting

Each of these is something that actually came up while building the notebook.

**`Repository not found` when cloning**
The address is mistyped: copy it from step 3 as it is, ending in `.git`.

**`ModuleNotFoundError: No module named 'optopro'`**
The library is not installed in the environment the notebook runs in: do step 4 there, or
pick the right kernel (step 6.3).

**`ModuleNotFoundError` for something you just installed**
The notebook is running against the wrong interpreter. Re-check step 6.3, then
**Restart Kernel** (the ↻ button in the notebook toolbar).

**`ImportError: cannot import name '_legacy_rng' from 'mne.utils.check'`**
A stale kernel: packages were upgraded while the kernel was still running, so it is
holding half-old, half-new modules. **Restart Kernel** and run again.

**`ModuleNotFoundError: No module named 'rtree'`** (brain maps)
Missed one of the extras: `python -m pip install rtree`.

**`Please install nest_asyncio to automagically launch the trame server`**
Missed one of the extras: `python -m pip install nest_asyncio`.

**A brain view is blank**
Some editors block the embedded 3-D frame. Re-run the cell; if it stays blank, the
notebook still works — only that one view is affected.

**The head-model download fails or hangs**
It needs to reach `doc.ibs.tu-berlin.de`. On a restricted network, download
`hm_icbm152.zip` elsewhere (the address is in `optopro/plots/brain.py`,
`HEAD_MODEL_URL`) and put it in the subfolder `26.5.1` of the cache folder named above.
