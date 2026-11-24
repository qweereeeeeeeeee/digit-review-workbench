"""Start the local report server with a stable project working directory."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8769)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('port must be between 1 and 65535')
    os.chdir(Path(__file__).resolve().parents[1])
    import uvicorn
    print(f'DeskLens: http://127.0.0.1:{args.port}/reports/comparison-003/report.html', flush=True)
    print('Keep this terminal open. Ctrl+C stops the local service.', flush=True)
    uvicorn.run('desklens.report_app:app', host='127.0.0.1', port=args.port)


if __name__ == '__main__':
    main()
