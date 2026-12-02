"""Starts the app as `streamlit run app/app.py` does, with the examples computed meanwhile
(preload.py), so they are ready when the page opens. The Dockerfile runs it; its arguments go to
streamlit run: python app/serve.py --server.port=8501 ...
"""

import sys
from pathlib import Path

from streamlit.web import cli

import preload

preload.start()
sys.argv = ["streamlit", "run", str(Path(__file__).with_name("app.py")), *sys.argv[1:]]
sys.exit(cli.main())
