#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI-Only Tic-Tac-Toe (Gemini is engine + referee) — Guarded v2 with Gemini and Strict Validation

- Llama directamente a Google Gemini (sin Ollama ni localhost).
- Fuerza JSON estricto con JSON Mode y un schema (min o rich).
- Valida que cada jugada sea legal (solo una celda cambia, turn++ coherente, etc.).
- Autocorrección si la respuesta del modelo no avanza correctamente.

Ejemplo de ejecución:
  python gemini_tictactoe.py --stateless --min-schema --temperature 0.0

Flags:
  --model NAME             default: gemini-2.5-flash
  --max-turns N            default: 20
  --max-retries N          default: 2
  --temperature FLOAT      default: 0.1
  --stateless              usar llamadas sin estado (recomendado)
  --min-schema             usar esquema mínimo (sin 'commentary')
  --one-shot               jugar toda la partida en una sola respuesta
"""

import argparse, json, os, sys, textwrap
from typing import Dict, Any, List, Optional, Tuple
from google import genai
from google.genai import types

# === Credenciales y cliente ===
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
if not GEMINI_API_KEY:
    print("ERROR: Debes exportar GEMINI_API_KEY antes de ejecutar.")
    sys.exit(1)

client = genai.Client(api_key=GEMINI_API_KEY)

# === Descripciones de esquema (solo para documentación/prompts) ===
RICH_SCHEMA_DESC = """
Return ONLY a single JSON object (no prose, no code fences) with keys:
{
  "turn": <int>,                                      // 0 for initial, then 1,2,3...
  "board": ["X"|"O"|" "] * 9,                          // 9 strings: "X","O"," "
  "last_move": {"player":"X"|"O"|null, "cell":1..9|null},
  "next_player": "X"|"O"|null,
  "status": "ongoing"|"X_wins"|"O_wins"|"draw",
  "winner": null|"X"|"O",
  "commentary": "<short sentence>"
}
"""

MIN_SCHEMA_DESC = """
Return ONLY a single JSON object (no prose, no code fences) with keys:
{
  "turn": <int>,                                      // 0 for initial, then 1,2,3...
  "board": ["X"|"O"|" "] * 9,                          // 9 strings: "X","O"," "
  "last_move": {"player":"X"|"O"|null, "cell":1..9|null},
  "next_player": "X"|"O"|null,
  "status": "ongoing"|"X_wins"|"O_wins"|"draw",
  "winner": null|"X"|"O"
}
"""

SYSTEM_PROMPT_BASE = """You are Tic-Tac-Toe Engine & Referee.
You alone maintain the complete game state, make legal moves for BOTH players, enforce rules, and declare X_wins/O_wins/draw.

Board cells are 1..9 (row-major):
 1 2 3
 4 5 6
 7 8 9

General rules per reply:
- On turn 0: EMPTY board, choose next_player, status="ongoing", last_move nulls, turn=0.
- If status is "ongoing": apply EXACTLY ONE legal move for next_player; update board, last_move, next_player (swap), turn++, and status.
- If game is over: set next_player to null and keep final status.
- Output MUST be strict JSON; no prose, no backticks, no chatter.
"""

INIT_USER = "Start a new game and output ONLY the INITIAL state JSON (turn=0, empty board)."
CONTINUE_USER_TEMPLATE = """Given the PREVIOUS state JSON below, apply EXACTLY ONE legal move for 'next_player' and return ONLY the UPDATED state JSON.
PREVIOUS_STATE:
{prev}
"""

ONE_SHOT_USER = """
Play an entire game from an empty board and return ONLY:
{
  "history": [
    // First element MUST be the initial state (turn=0, empty board, next_player set),
    // then one element per move until the game ends.
  ],
  "final": { /* equal to the last element in history */ }
}
No prose, no code fences, JSON only.
"""

def build_system_prompt(use_min_schema: bool) -> str:
    schema = MIN_SCHEMA_DESC if use_min_schema else RICH_SCHEMA_DESC
    return SYSTEM_PROMPT_BASE + "\nSchema to follow:\n" + textwrap.dedent(schema).strip()

def make_response_schema(use_min_schema: bool) -> types.Schema:
    """Gemini JSON Mode schema to force strict JSON."""
    base_props = {
        "turn": types.Schema(type=types.Type.INTEGER),
        "board": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
        "last_move": types.Schema(
            type=types.Type.OBJECT,
            properties={
                "player": types.Schema(type=types.Type.STRING, nullable=True),
                "cell": types.Schema(type=types.Type.INTEGER, nullable=True),
            },
            required=["player","cell"],
        ),
        "next_player": types.Schema(type=types.Type.STRING, nullable=True),
        "status": types.Schema(type=types.Type.STRING),
        "winner": types.Schema(type=types.Type.STRING, nullable=True),
    }
    required = ["turn","board","last_move","next_player","status","winner"]
    if not use_min_schema:
        # rich schema añade commentary (requerido)
        base_props["commentary"] = types.Schema(type=types.Type.STRING)
        required = required + ["commentary"]

    return types.Schema(
        type=types.Type.OBJECT,
        properties=base_props,
        required=required
    )

def call_llm(model: str, messages: list, temperature: float = 0.1, use_min_schema: bool = True) -> str:
    """
    Llama a Google Gemini directamente sin usar system_instruction.
    Combina el "system" + "user" en un único prompt y fuerza JSON Mode con schema.
    """
    system = "\n".join(m["content"] for m in messages if m.get("role") == "system")
    user   = "\n\n".join(m["content"] for m in messages if m.get("role") == "user")

    # Unimos todo en un solo prompt (primero las reglas del 'system', luego la instrucción del 'user')
    full_prompt = (system.strip() + "\n\n" + user.strip()).strip()

    response_schema = make_response_schema(use_min_schema)

    resp = client.models.generate_content(
        model=model,                     # p.ej. "gemini-2.5-flash"
        contents=full_prompt,            # << sin system_instruction
        config=types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=response_schema,
        ),
    )
    return resp.text  # JSON


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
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

REQUIRED_KEYS_RICH = ["turn","board","last_move","next_player","status","winner","commentary"]
REQUIRED_KEYS_MIN  = ["turn","board","last_move","next_player","status","winner"]

def minimal_progress_check(prev: Dict[str, Any], curr: Dict[str, Any], use_min_schema: bool) -> Tuple[bool, str]:
    required = REQUIRED_KEYS_MIN if use_min_schema else REQUIRED_KEYS_RICH
    for k in required:
        if k not in curr:
            return False, f"missing key '{k}'"

    if not isinstance(curr["board"], list) or len(curr["board"]) != 9:
        return False, "board must be a list of 9 items"

    # If prev was final, new state must remain final with no changes
    if prev.get("status") in ("X_wins","O_wins","draw"):
        if curr.get("status") not in ("X_wins","O_wins","draw"):
            return False, "previous state was final; new status must also be final"
        return True, "ok-final"

    # Must advance exactly one move
    if curr.get("turn") != prev.get("turn", -1) + 1:
        return False, f"turn did not increment by 1 (prev {prev.get('turn')} -> curr {curr.get('turn')})"

    diffs = diff_indices(prev["board"], curr["board"])
    if len(diffs) != 1:
        return False, f"expected exactly 1 changed cell, got {len(diffs)}"

    idx = diffs[0]
    changed_val = curr["board"][idx]
    if changed_val not in ("X","O"):
        return False, "changed cell must be 'X' or 'O'"

    lm = curr.get("last_move") or {}
    if lm.get("cell") != idx + 1:
        return False, "last_move.cell does not match changed index"
    if lm.get("player") != prev.get("next_player"):
        return False, "last_move.player must equal previous next_player"

    if curr.get("status") == "ongoing":
        if curr.get("next_player") != opposite(prev.get("next_player")):
            return False, "next_player did not alternate"
    else:  # final
        if curr.get("next_player") is not None:
            return False, "next_player must be null when game is final"

    return True, "ok"

def request_initial_state(model: str, temperature: float, use_min_schema: bool, stateless: bool) -> Dict[str, Any]:
    system = build_system_prompt(use_min_schema)
    messages = [{"role":"system","content": system}, {"role":"user","content": INIT_USER}]
    content = call_llm(model, messages, temperature, use_min_schema)
    obj = extract_json(content)
    if not obj:
        # one retry: ask to reprint JSON only
        messages.append({"role":"assistant","content": content})
        messages.append({"role":"user","content":"Reprint ONLY the INITIAL state JSON. No prose."})
        content = call_llm(model, messages, temperature, use_min_schema)
        obj = extract_json(content)
    return obj

def request_next_state(prev: Dict[str, Any], model: str, temperature: float, use_min_schema: bool, retries: int, stateless: bool) -> Dict[str, Any]:
    system = build_system_prompt(use_min_schema)
    if stateless:
        user = CONTINUE_USER_TEMPLATE.format(prev=json.dumps(prev, ensure_ascii=False))
        messages = [{"role":"system","content": system}, {"role":"user","content": user}]
    else:
        messages = [{"role":"system","content": system},
                    {"role":"user","content": INIT_USER},
                    {"role":"assistant","content": json.dumps(prev, ensure_ascii=False)},
                    {"role":"user","content":"Apply exactly one legal move and return ONLY the UPDATED state JSON."}]

    reply = call_llm(model, messages, temperature, use_min_schema)
    obj = extract_json(reply)

    attempt = 0
    last_reason = "unknown"
    while attempt <= retries:
        if obj is None:
            # Reprint JSON only
            messages += [{"role":"assistant","content": reply},
                         {"role":"user","content":"Your reply was not valid JSON. Reprint ONLY the UPDATED state JSON."}]
            reply = call_llm(model, messages, temperature, use_min_schema)
            obj = extract_json(reply)
            attempt += 1
            continue

        ok, why = minimal_progress_check(prev, obj, use_min_schema)
        if ok:
            return obj

        # Self-correction with explicit constraints
        last_reason = why
        correction = {
            "type":"progress_error",
            "reason": why,
            "requirements": {
                "turn": f"{prev.get('turn')} -> {prev.get('turn')+1}",
                "board_change": "exactly one index must change from ' ' to the player's mark",
                "last_move": "player == previous.next_player; cell matches changed index + 1",
                "next_player": "alternate unless status is final, then null"
            },
            "previous_state": prev
        }
        messages += [{"role":"assistant","content": json.dumps(obj, ensure_ascii=False)},
                     {"role":"user","content": "Self-correct and return ONLY a valid UPDATED state JSON.\n"+json.dumps(correction, ensure_ascii=False)}]
        reply = call_llm(model, messages, temperature, use_min_schema)
        obj = extract_json(reply)
        attempt += 1

    print("\n[Diagnostics] Last invalid reply:")
    print(reply if isinstance(reply, str) else json.dumps(reply, indent=2, ensure_ascii=False))
    raise RuntimeError(f"Model failed to produce a valid progressed state after retries. Last reason: {last_reason}")

def run_loop(args):
    state = request_initial_state(args.model, args.temperature, args.min_schema, args.stateless)
    if not state:
        print("Could not get initial JSON. Try --min-schema and --stateless, or lower temperature.")
        sys.exit(2)

    print("\n=== AI vs AI — Guarded v2 (Gemini) ===")
    print(f"Model: {args.model}")
    print(f"Initial (turn={state.get('turn')}), next={state.get('next_player')}, status={state.get('status')}")
    print_board(state.get("board", [" "]*9))

    for _ in range(args.max_turns):
        if state.get("status") in ("X_wins","O_wins","draw"):
            break
        state = request_next_state(state, args.model, args.temperature, args.min_schema, args.max_retries, args.stateless)
        lm = state.get("last_move") or {}
        print(f"Turn {state.get('turn')}: {lm.get('player')} -> cell {lm.get('cell')}")
        print_board(state.get("board", [" "]*9))

    print("\n=== Final (per AI referee) ===")
    print("Status:", state.get("status"))
    print("Winner:", state.get("winner"))
    if state.get("status") not in ("X_wins","O_wins","draw"):
        print("\n(Note) Safety stop reached without a final result.)")

def run_one_shot(args):
    system = build_system_prompt(args.min_schema)
    messages = [{"role":"system","content": system}, {"role":"user","content": ONE_SHOT_USER}]
    reply = call_llm(args.model, messages, args.temperature, args.min_schema)
    obj = extract_json(reply)
    if not obj or "history" not in obj or not isinstance(obj["history"], list) or not obj["history"]:
        print("One-shot: invalid JSON/history from model.")
        sys.exit(2)

    print("\n=== AI vs AI — One Shot (Gemini) ===")
    for st in obj["history"]:
        lm = st.get("last_move") or {}
        print(f"Turn {st.get('turn')}: {lm.get('player')} -> cell {lm.get('cell')}, status={st.get('status')}")
        print_board(st.get("board", [" "]*9))
    print("\nFinal:", obj.get("final", {}))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model",   default=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    p.add_argument("--max-turns", type=int, default=20)
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--stateless", action="store_true", help="Send full previous_state each turn (recommended).")
    p.add_argument("--min-schema", action="store_true", help="Use simpler schema (recommended for tiny/QAT models).")
    p.add_argument("--one-shot", action="store_true", help="Play the whole game in a single reply.")
    args = p.parse_args()

    print(f"[DEBUG] Using Gemini model: {args.model}")

    if args.one_shot:
        run_one_shot(args)
    else:
        run_loop(args)

if __name__ == "__main__":
    main()
