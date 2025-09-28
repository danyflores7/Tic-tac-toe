#!/usr/bin/env python3
"""
AI-Only Tic-Tac-Toe (LLM is engine + referee) — Guarded

Fixes:
- Break out of the "same move forever" loop by validating PROGRESS ONLY:
  * turn must increase by 1
  * exactly one board cell must change
  * last_move matches that cell and the player alternates (unless game is final)
- If progress is invalid, we ask the model to SELF-CORRECT and reprint valid JSON.
- Optional --one-shot lets the model simulate the whole game once and return JSON history.

Run:
  python ai_only_tictactoe_guarded.py
Flags:
  --api-url URL        (default: http://localhost:11434/api/chat)
  --model NAME         (default: gemma3:4b-it-qat)
  --max-turns 20
  --max-retries 2      (per turn, for self-correction)
  --one-shot           (single response with full game)
"""

import argparse, json, os, sys
from typing import Dict, Any, List, Optional

try:
    import requests
except ImportError:
    print("Please: pip install requests")
    sys.exit(1)

DEFAULT_API_URL = os.environ.get("API_URL", "http://localhost:11434/api/chat")
DEFAULT_MODEL   = os.environ.get("MODEL",   "gemma3:4b-it-qat")

SYSTEM_PROMPT = """You are Tic-Tac-Toe Engine & Referee.
You alone will maintain state, make legal moves for BOTH players, enforce rules, and declare X_wins/O_wins/draw.
Return ONLY JSON (no prose, no code fences).

Cells 1..9 are row-major:
 1 2 3
 4 5 6
 7 8 9

Schema for EACH reply (single object):
{
  "turn": <int>,                                      // 0 for initial, then 1,2,3...
  "board": [" ", " ", " ", " ", " ", " ", " ", " ", " "],  // 9 strings: "X","O"," "
  "last_move": {"player": "X"|"O"|null, "cell": 1|2|...|9|null},
  "next_player": "X"|"O"|null,
  "status": "ongoing"|"X_wins"|"O_wins"|"draw",
  "winner": null|"X"|"O",
  "commentary": "<short sentence>",
  "board_signature": "<the 9 cells concatenated, e.g. 'X OX  O  '>" // must match board
}

Rules:
- On turn 0: EMPTY board, choose next_player, status="ongoing", last_move nulls, turn=0.
- On each subsequent reply when status is "ongoing":
    * Apply EXACTLY ONE legal move for next_player.
    * Update board, last_move, next_player (swap), turn++, commentary, status.
- If game is over: set next_player to null and keep final status.
- Always keep board_signature consistent with board.
- DO NOT include any text other than the JSON object.
"""

INIT_USER = "Start a new game. Output ONLY the INITIAL state JSON (turn=0)."
CONTINUE_USER = "Apply EXACTLY ONE legal move and return ONLY the UPDATED state JSON."

ONE_SHOT_USER = """Play an entire game from an empty board and return ONLY this JSON:
{
  "history": [
    // First element MUST be the initial state (turn=0, empty board, next_player set)
    // Then one element per move until game ends.
    // Each element must match the per-turn schema in the system prompt, including board_signature.
  ],
  "final": { /* equal to the last element in history */ }
}"""

def call_llm(api_url: str, model: str, messages: list, temperature: float = 0.1) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature}
    }
    r = requests.post(api_url, json=payload, timeout=60)
    r.raise_for_status()
    data = r.json()
    if isinstance(data, dict):
        if "message" in data and isinstance(data["message"], dict):
            return data["message"].get("content", "")
        if "messages" in data and isinstance(data["messages"], list):
            for m in reversed(data["messages"]):
                if m.get("role") == "assistant":
                    return m.get("content", "")
    raise RuntimeError("Unexpected LLM response shape.")

def extract_json(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        # salvage { ... }
        s, e = text.find("{"), text.rfind("}")
        if s != -1 and e != -1 and e > s:
            try:
                return json.loads(text[s:e+1])
            except Exception:
                return None
        return None

def print_board(board: List[str]):
    def c(i): return board[i] if board[i] in ("X","O") else str(i+1)
    print(f"\n {c(0)} | {c(1)} | {c(2)} ")
    print("---+---+---")
    print(f" {c(3)} | {c(4)} | {c(5)} ")
    print("---+---+---")
    print(f" {c(6)} | {c(7)} | {c(8)} \n")

def diff_indices(a: List[str], b: List[str]) -> List[int]:
    return [i for i in range(9) if a[i] != b[i]]

def opposite(p: Optional[str]) -> Optional[str]:
    return "O" if p == "X" else ("X" if p == "O" else None)

def progress_ok(prev: Dict[str, Any], curr: Dict[str, Any]) -> (bool, str):
    """Minimal progress checks (no win logic)."""
    try:
        # schema presence
        for k in ["turn","board","last_move","next_player","status","winner","board_signature"]:
            if k not in curr: return False, f"missing key {k}"
        if not isinstance(curr["board"], list) or len(curr["board"]) != 9:
            return False, "board must be 9 items"
        # board_signature consistency
        if "".join(curr["board"]) != curr["board_signature"]:
            return False, "board_signature mismatch"

        # if prev final -> shouldn't continue changing (but we'll allow final -> final, no move)
        if prev.get("status") in ("X_wins","O_wins","draw"):
            return curr.get("status") in ("X_wins","O_wins","draw"), "game was already final"

        # must advance exactly 1 move
        if curr["turn"] != prev["turn"] + 1:
            return False, "turn did not increment by 1"
        diffs = diff_indices(prev["board"], curr["board"])
        if len(diffs) != 1:
            return False, f"board changed in {len(diffs)} cells (expected 1)"
        idx = diffs[0]
        lm = curr["last_move"] or {}
        if lm.get("cell") != idx + 1:
            return False, "last_move.cell does not match changed index"
        if curr["board"][idx] not in ("X","O"):
            return False, "changed cell is not X or O"
        # player alternation (unless became final in this move -> next_player may be null)
        expected_player = prev.get("next_player")
        if lm.get("player") != expected_player:
            return False, "last_move.player does not match previous next_player"
        if curr.get("status") == "ongoing":
            if curr.get("next_player") != opposite(expected_player):
                return False, "next_player did not alternate"
        else:
            if curr.get("next_player") is not None:
                return False, "next_player should be null when game is final"

        return True, "ok"
    except Exception as e:
        return False, f"exception in progress_ok: {e}"

def guarded_step(messages: list, prev: Dict[str, Any], api_url: str, model: str, max_retries: int) -> Dict[str, Any]:
    # Ask for the next move
    messages.append({"role":"user","content": CONTINUE_USER})
    reply = call_llm(api_url, model, messages)
    cand = extract_json(reply)

    for attempt in range(max_retries + 1):
        if cand is None:
            # ask to reprint JSON
            messages.append({"role":"assistant","content": reply})
            messages.append({"role":"user","content": "Your reply was not valid JSON. Reprint the UPDATED state JSON only."})
            reply = call_llm(api_url, model, messages)
            cand = extract_json(reply)
            continue

        ok, why = progress_ok(prev, cand)
        if ok:
            return cand

        # Ask the model to self-correct with explicit, machine-readable constraints
        messages.append({"role":"assistant","content": json.dumps(cand, ensure_ascii=False)})
        correction = {
            "type": "progress_error",
            "reason": why,
            "requirements": {
                "turn": f"{prev.get('turn')} -> {prev.get('turn')+1}",
                "board_change": "exactly one index must change from ' ' to the player's mark",
                "last_move": "player must equal previous next_player; cell must match the changed index + 1",
                "next_player": "alternate unless status is final, then null",
                "board_signature": "must equal the 9 board cells concatenated"
            },
            "previous_state": prev
        }
        messages.append({"role":"user","content": "Self-correct. The previous JSON violated constraints. "
                                                 "Return ONLY a corrected UPDATED state JSON.\n" +
                                                 json.dumps(correction, ensure_ascii=False)})
        reply = call_llm(api_url, model, messages)
        cand = extract_json(reply)

    raise RuntimeError("Model failed to produce a valid progressed state after retries.")

def run_one_shot(api_url: str, model: str):
    messages = [
        {"role":"system", "content": SYSTEM_PROMPT},
        {"role":"user",   "content": ONE_SHOT_USER},
    ]
    reply = call_llm(api_url, model, messages)
    obj = extract_json(reply)
    if not obj or "history" not in obj or not isinstance(obj["history"], list) or not obj["history"]:
        print("One-shot: invalid JSON/history from model.")
        sys.exit(2)

    print("\n=== AI vs AI — One Shot ===")
    for st in obj["history"]:
        print(f"Turn {st.get('turn')}: last={st.get('last_move')}, next={st.get('next_player')}, status={st.get('status')}")
        print_board(st.get("board", [" "]*9))
        if st.get("commentary"): print("AI:", st["commentary"])
    print("\nFinal:", obj.get("final", {}))

def run_loop(api_url: str, model: str, max_turns: int, max_retries: int):
    messages = [
        {"role":"system", "content": SYSTEM_PROMPT},
        {"role":"user",   "content": INIT_USER}
    ]
    init = extract_json(call_llm(api_url, model, messages))
    if not init:
        messages.append({"role":"user", "content": "Your last reply was not valid JSON. Reprint the INITIAL state JSON only."})
        init = extract_json(call_llm(api_url, model, messages))
        if not init:
            print("Could not get initial JSON.")
            sys.exit(2)

    messages.append({"role":"assistant", "content": json.dumps(init, ensure_ascii=False)})
    print("\n=== AI vs AI — Guarded ===")
    print(f"Model: {model}  |  Endpoint: {api_url}")
    print(f"Initial (turn={init.get('turn')}), next={init.get('next_player')}, status={init.get('status')}")
    print_board(init.get("board", [" "]*9))

    state = init
    for _ in range(max_turns):
        if state.get("status") in ("X_wins","O_wins","draw"):
            break
        new_state = guarded_step(messages, state, api_url, model, max_retries)
        messages.append({"role":"assistant", "content": json.dumps(new_state, ensure_ascii=False)})

        lm = new_state.get("last_move") or {}
        print(f"Turn {new_state.get('turn')}: {lm.get('player')} -> cell {lm.get('cell')}")
        print_board(new_state.get("board", [" "]*9))
        if new_state.get("commentary"): print("AI:", new_state["commentary"])

        state = new_state

    print("\n=== Final (per AI referee) ===")
    print("Status:", state.get("status"))
    print("Winner:", state.get("winner"))
    if state.get("commentary"): print("AI Final Note:", state["commentary"])
    if state.get("status") not in ("X_wins","O_wins","draw"):
        print("\n(Note) Safety stop reached without a final result. Raise --max-turns if desired.)")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--api-url", default=DEFAULT_API_URL)
    p.add_argument("--model",   default=DEFAULT_MODEL)
    p.add_argument("--max-turns", type=int, default=20)
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--one-shot", action="store_true")
    args = p.parse_args()
    if args.one_shot:
        run_one_shot(args.api_url, args.model)
    else:
        run_loop(args.api_url, args.model, args.max_turns, args.max_retries)

if __name__ == "__main__":
    main()
