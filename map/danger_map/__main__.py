"""python -m danger_map  ->  serve on HOST:PORT (default 127.0.0.1:8000)."""
import os

import uvicorn


def main() -> None:
    uvicorn.run("danger_map.app:create_app", factory=True,
                host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()
