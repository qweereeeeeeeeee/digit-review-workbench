"""Serve private comparison reports and region inference on one local origin."""
import os
from pathlib import Path
from fastapi.staticfiles import StaticFiles
from .api import app

report_root = Path(os.getenv('DESKLENS_REPORT_ROOT', 'data/recognition-upgrade'))
report_root.mkdir(parents=True, exist_ok=True)
app.mount('/reports', StaticFiles(directory=report_root, html=True), name='private-reports')
