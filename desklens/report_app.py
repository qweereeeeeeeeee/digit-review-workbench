"""Serve private comparison reports and region inference on one local origin."""
import os
from pathlib import Path
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from .exam_page import homepage
from .api import app

report_root = Path(os.getenv('DESKLENS_REPORT_ROOT', 'data/recognition-upgrade'))
report_root.mkdir(parents=True, exist_ok=True)
@app.get('/',response_class=HTMLResponse)
def exam_home():
    return homepage(report_root)

app.mount('/reports', StaticFiles(directory=report_root, html=True), name='private-reports')
