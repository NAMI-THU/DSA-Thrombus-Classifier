# -*- coding: utf-8 -*-
"""
Standalone entry point for the Thrombus classification backend.

Unlike `flask run`, this starts the WSGI server programmatically so the
service can be frozen into a self-contained executable with PyInstaller.
Do NOT enable the reloader/debugger here - in a frozen build the reloader
would try to re-exec the bundle and fail.
"""
import os

from app import app

if __name__ == "__main__":
    host = os.environ.get("AISERVICE_HOST", "127.0.0.1")
    port = int(os.environ.get("AISERVICE_PORT", "5000"))
    print(f"Starting Thrombus backend on http://{host}:{port}")
    # threaded=True so the UI can issue concurrent requests;
    # use_reloader=False and debug=False are required inside a frozen build.
    app.run(host=host, port=port, threaded=True, debug=False, use_reloader=False)
