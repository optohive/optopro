"""The example computed as the server starts, before anyone opens the page: its branches, with
what their views read (the blocks, the tests, the activation and the heads), into the caches the
page reads (pipelines), so opening it, and switching between its views, finds them ready.
Started by serve.py.
"""

import contextlib
import threading
import time

from streamlit import runtime

import groups
import pipelines
import store

CHROMOS = ["HbO", "HbR"]


def quiet(text: str):
    return contextlib.nullcontext()


def measurement(path, settings: dict):
    """An example as its page runs it: its age, tasks and branches."""
    import heads  # once the server runs: heads.py registers plotly.js with it

    age = groups.ages_of([path], settings)[path]
    raw = pipelines.load(str(path), age)
    tasks = groups.tasks_of(path, settings, raw)
    branches = settings.get("branches", {"A": store.PRESET_STEPS})
    recipes = [()]  # the recording as measured, drawn with every branch
    for name, b in branches.items():
        recipe = pipelines.recipe_of(b, pipelines.defaults(b, raw, tasks))
        if not pipelines.run(str(path), age, name, recipe, quiet)[1]:
            recipes.append(tuple(recipe))
    heads.head_data(str(path), age)
    for recipe in recipes:  # called as app.py calls them, so the cache keys match
        for task in tasks:
            heads.paint(str(path), age, pipelines.activation(str(path), age, recipe, task))
            for chromo in CHROMOS:
                pipelines.averaged(str(path), age, recipe, task, chromo)
                pipelines.tests(str(path), age, recipe, task, False, chromo)
                pipelines.tests(str(path), age, recipe, task, True, chromo)  # regions


def examples():
    while not runtime.exists():  # the page's caches are the server's: wait for it
        time.sleep(0.2)
    settings = store.read()
    for path in store.EXAMPLES:
        try:
            measurement(path, settings)
        except Exception as failure:  # the page computes it then, and says what went wrong
            print(f"preload: {path.name}: {failure}", flush=True)


def start():
    threading.Thread(target=examples, name="preload", daemon=True).start()
