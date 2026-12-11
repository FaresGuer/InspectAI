"""Start the API with environment-configured loopback binding."""

import uvicorn

from inspectai_backend.config import Settings
from inspectai_backend.main import create_app


def main() -> None:
    """Run the local API; invalid configuration fails before opening a socket."""
    settings = Settings()
    uvicorn.run(
        create_app(settings),
        host=settings.app_host,
        port=settings.app_port,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
