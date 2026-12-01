"""Start the chat server: python -m server --ckpt out/sft_42m/best.pt"""

import argparse

import uvicorn

from server.app import create_app_from_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the BabyGPT chat server.")
    parser.add_argument("--ckpt", required=True, help="chat model checkpoint (best.pt)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--db", default="out/chats.db", help="SQLite file for chat history")
    parser.add_argument(
        "--index", default="indexes/simple_wiki", help="Wikipedia search index (if built)"
    )
    parser.add_argument(
        "--memory", type=int, default=1, help="past exchanges the model sees (1 = only the latest)"
    )
    parser.add_argument(
        "--rag",
        default="context",
        choices=["context", "tool"],
        help="context: look the question up first (v1.5); tool: model calls <search> (v1.3-4)",
    )
    args = parser.parse_args()
    app = create_app_from_checkpoint(
        args.ckpt,
        args.device,
        index=args.index,
        db_path=args.db,
        memory_turns=args.memory,
        rag=args.rag,
    )
    print(f"BabyGPT chat on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
