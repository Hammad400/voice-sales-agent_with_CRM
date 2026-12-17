"""Text-only terminal chat to test the agent BEFORE adding voice. Run: python chat_cli.py"""
import asyncio

from agent import SalesAgent


async def main():
    agent = SalesAgent()
    await agent.start()
    print("Sales agent ready. Type a request, '/reset' to start over, 'quit' to exit.\n")
    while True:
        text = input("You: ").strip()
        if text.lower() in {"quit", "exit"}:
            break
        if text == "/reset":
            await agent.reset()
            print("(conversation reset)")
            continue
        if not text:
            continue
        out = await agent.chat(text)
        if out["tool_log"]:
            print("\n--- tools ---\n" + out["tool_log"] + "\n-------------")
        print(f"Agent: {out['reply']}\n")


if __name__ == "__main__":
    asyncio.run(main())
