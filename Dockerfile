# optopro's browser app (app/app.py, Streamlit).
# Run from the repository folder: docker compose up
FROM python:3.12-slim
# OSMesa: pyvista draws the brain maps off-screen, a container has no display
RUN apt-get update && apt-get install -y --no-install-recommends libosmesa6 && rm -rf /var/lib/apt/lists/*
ENV VTK_DEFAULT_OPENGL_WINDOW=vtkOSOpenGLRenderWindow
WORKDIR /work
# optopro from this repository, editable: compose mounts the repository over /work, so the code that runs
# is always the checkout's, on any branch. Rebuild (docker compose build) only when pyproject.toml changes.
# shortcut: from the repository while it is private, switch to `pip install optopro` once it is public
COPY pyproject.toml README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY optopro optopro
# streamlit pinned: the version the app was tested with
# plotly: the heads in the app (app/heads.js loads its plotly.js from this package: offline)
RUN pip install --no-cache-dir -e . streamlit==1.67.0 plotly==6.3.0
EXPOSE 8501
# headless: no first-run prompt; no usage statistics sent; viewer toolbar: no Deploy button;
# no magic: a bare expression in app.py (e.g. o.conc) is not printed onto the page; light only, the
# buttons, chips and sliders in OptoHive's green (its logo's); uploads up to 4 GB (default: 200 MB)
# serve.py: streamlit run app/app.py, the examples computed meanwhile (app/preload.py)
CMD ["python", "app/serve.py", "--server.address=0.0.0.0", "--server.headless=true", \
     "--browser.gatherUsageStats=false", "--client.toolbarMode=viewer", "--runner.magicEnabled=false", \
     "--theme.base=light", "--theme.primaryColor=#3b8a92", "--server.maxUploadSize=4000"]
