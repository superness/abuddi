"""
Fire-and-capture conversation tests. No assertions - just run and read the output.
Usage:
  python conversations.py              # run all
  python conversations.py greeting     # run specific scenarios by name
"""

import asyncio
import sys
from engine import create_session, chat_session

SEP = "=" * 60


async def run_scenario(name: str, turns: list[str], session_id: str = None) -> str:
    if session_id is None:
        session = create_session()
        session_id = session["id"]
    print(f"\n{SEP}")
    print(f"SCENARIO: {name}")
    print(SEP)
    for message in turns:
        print(f"\nYou: {message}")
        response = ""
        async for event in chat_session(session_id, message):
            if event["event"] == "tool_call":
                args = event["data"]["args"]
                args_str = ", ".join(f"{k}={repr(v)}" for k, v in args.items())
                print(f">> calling {event['data']['name']}({args_str})")
            elif event["event"] == "warning":
                print(f"[warning] {event['data']['message']}")
            elif event["event"] == "done":
                response = event["data"].get("response", event["data"].get("full_response", ""))
        print(f"Assistant: {response}")
    return session_id


# -- Basic --

async def scenario_greeting():
    await run_scenario("greeting", ["Say hello and tell me what you can do."])


async def scenario_write_file():
    await run_scenario("write_file", ["Write a file called hello.txt with the content 'it works'"])


async def scenario_read_file():
    await run_scenario("read_file", [
        "Write a file called hello.txt with the content 'it works'",
        "Read the file hello.txt",
    ])


async def scenario_list_directory():
    await run_scenario("list_directory", ["List the files in the current directory"])


async def scenario_missing_file():
    await run_scenario("missing_file", ["Read a file called this_does_not_exist.txt"])


async def scenario_run_command():
    await run_scenario("run_command", ["Run this command: echo it works"])


async def scenario_multi_turn():
    sid = await run_scenario("multi_turn (1/2) - write",
                       ["Write a file called memory.txt with the content 'remember this'"])
    await run_scenario("multi_turn (2/2) - recall",
                 ["What did you just write into that file, and what was the filename?"],
                 session_id=sid)


async def scenario_chained_tools():
    await run_scenario("chained_tools", [
        "List this directory, then read the contents of main.py and summarise what it does in one sentence.",
    ])


# -- Complex --

async def scenario_write_and_run():
    await run_scenario("write_and_run", [
        "Write a file called greet.py with this content: print('Hello from a generated script!')",
        "Now run that script using Python",
    ])


async def scenario_read_modify_write():
    await run_scenario("read_modify_write", [
        "Write a file called counter.txt with the content '0'",
        "Read counter.txt, add 1 to the number, and write the result back to the file",
        "Read counter.txt and tell me what it contains now",
    ])


async def scenario_multi_file():
    await run_scenario("multi_file", [
        "Write three files: one.txt with 'first', two.txt with 'second', three.txt with 'third'",
        "List the directory and confirm all three files are there",
        "Read all three files and tell me their contents",
    ])


async def scenario_self_inspection():
    await run_scenario("self_inspection", [
        "Read the file tools.py and explain what each function does in plain English",
    ])


async def scenario_git_status():
    await run_scenario("git_status", [
        "Run git log --oneline -5 and tell me what the last 5 commits were",
    ])


async def scenario_data_generation():
    await run_scenario("data_generation", [
        "Write a CSV file called people.csv with a header row (name,age,city) and 5 made-up rows of data",
        "Read people.csv back and tell me how many people are from each city",
    ])


async def scenario_error_and_recovery():
    await run_scenario("error_and_recovery", [
        "Read a file called config.json",
        "Since that file doesn't exist, create it with JSON content: {\"debug\": true, \"version\": \"1.0\"}",
        "Now read config.json and tell me what debug is set to",
    ])


async def scenario_system_info():
    await run_scenario("system_info", [
        "Run a command to find out how much free disk space I have on C:",
        "Run a command to show me the current Python version installed",
        "Summarise what you found in one sentence",
    ])


async def scenario_code_generation():
    await run_scenario("code_generation", [
        "Write a Python script called word_count.py that reads a file path from sys.argv[1] and prints the number of words in that file",
        "Now run that script on main.py and tell me how many words it has",
    ])


# -- Self-iteration --

async def scenario_add_tool():
    await run_scenario("add_tool", [
        "Read tools.py so you understand its structure.",
        "Add a new tool called get_datetime that returns the current date and time as a string. "
        "Add it to the TOOLS dict and TOOL_SCHEMAS list following the same pattern as the existing tools. "
        "Write the updated file.",
        "Read tools.py back and confirm the new tool is there.",
    ])


async def scenario_improve_system_prompt():
    await run_scenario("improve_system_prompt", [
        "Read engine.py and find the build_system_prompt function. Tell me what you think is missing or could be improved about it.",
        "Rewrite the function with your improvements and write it back to engine.py.",
        "Read engine.py and show me just the build_system_prompt function as it stands now.",
    ])


async def scenario_write_own_test():
    await run_scenario("write_own_test", [
        "Read tests/test_tools.py so you understand the testing patterns used.",
        "Write a new test called test_write_file_overwrites_existing that verifies write_file overwrites an existing file's content. Add it to the test file.",
        "Run the test suite and tell me if the new test passes.",
    ])


async def scenario_refactor_self():
    await run_scenario("refactor_self", [
        "Read tools.py. The three file-related functions (write_file, read_file, list_directory) all open or access the filesystem directly. "
        "What small improvement could make all three more consistent or robust? Describe it before doing anything.",
        "Apply the improvement you described. Write the updated tools.py.",
        "Run the test suite to confirm nothing broke.",
    ])


async def scenario_self_extend_conversation():
    await run_scenario("self_extend_conversation", [
        "Read conversations.py and understand how scenarios are structured.",
        "Add a new scenario called scenario_count_lines that asks the assistant to: "
        "write a file called sample.txt with 5 lines of text, then run a PowerShell command to count the lines, "
        "then report the count. Register it in the SCENARIOS list.",
        "Read conversations.py back and confirm the new scenario appears in the SCENARIOS list.",
    ])


async def scenario_debug_self():
    await run_scenario("debug_self", [
        "Read engine.py. The try_parse_text_tool_call function returns None for any content that doesn't start with '{'. "
        "But what if a model returns a tool call wrapped in markdown code fences like ```json\\n{...}\\n```? "
        "Describe how you would fix that edge case.",
        "Apply the fix to engine.py.",
        "Read engine.py back and show me just the updated try_parse_text_tool_call function.",
    ])


# -- Runner --

SCENARIOS = [
    scenario_greeting, scenario_write_file, scenario_read_file, scenario_list_directory,
    scenario_missing_file, scenario_run_command, scenario_multi_turn, scenario_chained_tools,
    scenario_write_and_run, scenario_read_modify_write, scenario_multi_file,
    scenario_self_inspection, scenario_git_status, scenario_data_generation,
    scenario_error_and_recovery, scenario_system_info, scenario_code_generation,
    scenario_add_tool, scenario_improve_system_prompt, scenario_write_own_test,
    scenario_refactor_self, scenario_self_extend_conversation, scenario_debug_self,
]

async def main():
    names = set(sys.argv[1:])
    for fn in SCENARIOS:
        label = fn.__name__.replace("scenario_", "")
        if not names or label in names:
            await fn()
    print(f"\n{SEP}")
    print("Done.")

if __name__ == "__main__":
    asyncio.run(main())

