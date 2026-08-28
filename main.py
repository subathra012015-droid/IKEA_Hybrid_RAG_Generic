"""
Main entry point for the Generic Hybrid RAG Customer Assistant.

The application itself is generic.

The actual knowledge source, such as IKEA FAQ or another website,
is supplied through configuration rather than being hard-coded here.
"""

from backend.a01_config.a01_3_config_loader import get_config
from backend.a01_config.a01_4_logging import configure_logging
from backend.a06_runtime.a06_2_chat_bootstrap import build_chat_assistant


def print_header(title: str) -> None:
    """
    Print a clean terminal section header.
    """

    print("=" * 70)
    print(title.upper())
    print("=" * 70)


def run_terminal_chat(assistant) -> None:
    """
    Run the command-line conversation loop.

    Exit and clear commands are read from application configuration
    so the runtime remains configuration-driven.
    """

    config = get_config()

    terminal_config = config.app.ui.get("terminal", {})

    exit_commands = {
        str(command).strip().lower()
        for command in terminal_config.get(
            "exit_commands",
            ["exit", "quit"],
        )
    }

    clear_commands = {
        str(command).strip().lower()
        for command in terminal_config.get(
            "clear_commands",
            ["clear"],
        )
    }

    application_name = str(
        config.app.application.get(
            "name",
            "Hybrid RAG Customer Assistant",
        )
    )

    print()
    print_header(application_name)
    print()

    while True:
        try:
            user_input = input("You: ").strip()

            if not user_input:
                print()
                continue

            normalized_input = user_input.lower()

            # ----------------------------------------------------
            # Exit application.
            # ----------------------------------------------------
            if normalized_input in exit_commands:
                print()
                print("Assistant: Goodbye.")
                break

            # ----------------------------------------------------
            # Clear conversation history when supported.
            # ----------------------------------------------------
            if normalized_input in clear_commands:
                if hasattr(assistant, "clear_history"):
                    assistant.clear_history()

                print()
                print("Assistant: Conversation history cleared.")
                print()
                continue

            # ----------------------------------------------------
            # Send the user's question through the RAG pipeline.
            # ----------------------------------------------------
            result = assistant.invoke(user_input)

            # The assistant pipeline may return either a plain string
            # or a structured dictionary depending on implementation.
            if isinstance(result, dict):
                answer = (
                    result.get("answer")
                    or result.get("response")
                    or result.get("output")
                    or str(result)
                )
            else:
                answer = str(result)

            print()
            print("Assistant:")
            print(answer)
            print()

        except KeyboardInterrupt:
            print()
            print("Assistant: Goodbye.")
            break

        except Exception as exc:
            print()
            print("Assistant: An error occurred while processing the request.")
            print(f"Development error: {exc}")
            print()


def main() -> None:
    """
    Start the Generic Hybrid RAG application.
    """

    configure_logging()

    config = get_config()

    application_name = str(
        config.app.application.get(
            "name",
            "Hybrid RAG Customer Assistant",
        )
    )

    print()
    print_header(application_name)
    print("Fast local-snapshot startup")
    print_header("")
    print()

    assistant = build_chat_assistant()

    run_terminal_chat(assistant)


if __name__ == "__main__":
    main()
