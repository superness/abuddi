import asyncio
from engine import create_session, chat_session


async def run():
    print("LocalLLM ready. Type 'exit' to quit.\n")
    session = create_session()
    session_id = session["id"]
    print(f"Session: {session_id}\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if user_input.lower() in ("exit", "quit"):
            print("Goodbye.")
            break
        if not user_input:
            continue

        async for event in chat_session(session_id, user_input):
            if event["event"] == "token":
                print(event["data"]["text"], end="", flush=True)
            elif event["event"] == "tool_call":
                args = event["data"]["args"]
                args_str = ", ".join(f"{k}={repr(v)}" for k, v in args.items())
                print(f"\n>> calling {event['data']['name']}({args_str})")
            elif event["event"] == "warning":
                print(f"[warning] {event['data']['message']}")
            elif event["event"] == "done":
                print("\n")
            elif event["event"] == "error":
                print(f"\nError: {event['data']['message']}\n")


if __name__ == "__main__":
    asyncio.run(run())
