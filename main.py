from backend.a01_config.a01_4_logging import configure_logging
from backend.a06_runtime.a06_2_chat_bootstrap import build_chat_assistant
from backend.a05_rag.a05_9_pipeline import run_terminal_chat


def main() -> None:
    configure_logging()

    print("=" * 70)
    print("HYBRID RAG CUSTOMER ASSISTANT")
    print("Fast local-snapshot startup")
    print("=" * 70)

    assistant = build_chat_assistant()
    run_terminal_chat(assistant)


if __name__ == "__main__":
    main()
