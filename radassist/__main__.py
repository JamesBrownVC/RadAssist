"""RadAssist CLI entrypoint — launches the FastAPI server.

Usage:
    python -m radassist
"""

import uvicorn

from radassist.api import create_app

app = create_app()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
