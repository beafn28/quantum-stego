import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (os.path.join(HERE, "..", "scripts"), os.path.join(HERE, "..")):
    if os.path.exists(os.path.join(cand, "democ.py")):
        sys.path.insert(0, os.path.abspath(cand)); break

GREEN, RED, GREY, BOLD, END = "\033[32m", "\033[31m", "\033[90m", "\033[1m", "\033[0m"
if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
    GREEN = RED = GREY = BOLD = END = ""

def title(t):
    print(f"\n{BOLD}{'=' * 72}\n{t}\n{'=' * 72}{END}")

def yes_no(b):
    return f"{GREEN}YES{END}" if b else f"{RED}NO{END}"
