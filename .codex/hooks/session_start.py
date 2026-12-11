import json
import sys
from datetime import UTC, datetime
from pathlib import Path


def main() -> None:
    event = json.load(sys.stdin)

    log_file = Path(__file__).with_name("debug.log")

    with log_file.open("a", encoding="utf-8") as log:
        log.write(
            f"{datetime.now(UTC).isoformat()} "
            f"event={event.get('hook_event_name')} "
            f"session={event.get('session_id')}\n"
        )

    print(
        json.dumps({
            "systemMessage": "Nexora SessionStart hook executed successfully."
        })
    )


if __name__ == "__main__":
    main()
