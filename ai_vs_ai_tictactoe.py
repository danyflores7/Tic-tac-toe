#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI vs AI Tic-Tac-Toe (Gemini, DeepSeek, ChatGPT/OpenAI)
- Dos AIs juegan (X y O).
- Un tercer LLM hace de árbitro (aplica jugadas, mantiene estado, decide ganador).
- Strict JSON + validaciones (turn++ y solo una celda cambia).
- Retries/backoff básicos para 429/503 en Gemini.

Env vars:
  GEMINI_API_KEY
  GEMINI_MODEL            (default: gemini-2.5-flash)

  DEEPSEEK_API_KEY
  DEEPSEEK_MODEL          (default: deepseek-chat)
  DEEPSEEK_BASE_URL       (default: https://api.deepseek.com)

  OPENAI_API_KEY
  OPENAI_MODEL            (default: gpt-5-mini)
  OPENAI_BASE_URL         (opcional; por defecto usa el de OpenAI)

Install:
  pip install google-genai openai
"""

import os, json, sys, argparse, textwrap, re, time
from typing import Dict, Any, List, Optional, Tuple

# ==== Providers ====
from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError
from openai import OpenAI as OpenAIClient  # sirve para DeepSeek (base_url) y para OpenAI oficial

# ---------- Utilities ----------
EMPTY = " "  # representación estandarizada de celda vacía

def extract_json(text: str) -> Optional[Dict[str, Any]]:
    text = (text or "").strip()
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

def cell_norm(x: Any) -> str:
    return x if x in ("X","O") else EMPTY

def normalize_board(board: List[Any]) -> List[str]:
    if not isinstance(board, list) or len(board) != 9:
        return [EMPTY]*9
    return [cell_norm(v) for v in board]

def sanitize_state(state: Dict[str, Any]) -> Dict[str, Any]:
    s = dict(state or {})
    s["board"] = normalize_board(s.get("board", []))

    lm = s.get("last_move") or {}
    lm_player = lm.get("player")
    lm_cell = lm.get("cell")
    s["last_move"] = {
        "player": lm_player if lm_player in ("X","O") else None,
        "cell": int(lm_cell) if isinstance(lm_cell, int) else None,
    }

    status = s.get("status")
    if status in ("X_wins","O_wins","draw"):
        s["next_player"] = None
    else:
        nxt = s.get("next_player")
        s["next_player"] = nxt if nxt in ("X","O") else None

    w = s.get("winner")
    s["winner"] = w if w in ("X","O") else None
    return s

def diff_indices(a: List[str], b: List[str]) -> List[int]:
    return [i for i in range(9) if cell_norm(a[i]) != cell_norm(b[i])]

def opposite(p: Optional[str]) -> Optional[str]:
    return "O" if p == "X" else ("X" if p == "O" else None)

REQUIRED_KEYS_RICH = ["turn","board","last_move","next_player","status","winner","commentary"]
REQUIRED_KEYS_MIN  = ["turn","board","last_move","next_player","status","winner"]

def minimal_progress_check(prev: Dict[str, Any], curr: Dict[str, Any], use_min_schema: bool) -> Tuple[bool, str]:
    required = REQUIRED_KEYS_MIN if use_min_schema else REQUIRED_KEYS_RICH
    for k in required:
        if k not in curr:
            return False, f"missing key '{k}'"
    if not isinstance(curr.get("board"), list) or len(curr["board"]) != 9:
        return False, "board must be a list of 9 items"

    # Si prev era final, curr también debe ser final
    if prev.get("status") in ("X_wins","O_wins","draw"):
        return curr.get("status") in ("X_wins","O_wins","draw"), "ok-final"

    # Debe avanzar exactamente una jugada
    if curr.get("turn") != prev.get("turn", -1) + 1:
        return False, f"turn did not increment by 1 (prev {prev.get('turn')} -> curr {curr.get('turn')})"

    diffs = diff_indices(prev["board"], curr["board"])
    if len(diffs) != 1:
        return False, f"expected exactly 1 changed cell, got {len(diffs)}"

    idx = diffs[0]
    changed_val = cell_norm(curr["board"][idx])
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
    else:
        if curr.get("next_player") is not None:
            return False, "next_player must be null when game is final"

    return True, "ok"


# ---------- Prompts & Schemas ----------
RICH_SCHEMA_DESC = """
Return ONLY a single JSON object (no prose) with keys:
{
  "turn": <int>,                                      // 0 for initial, then 1,2,3...
  "board": ["X"|"O"|" "] * 9,                          // 9 strings: "X","O"," " (EMPTY MUST BE exactly " ")
  "last_move": {"player":"X"|"O"|null, "cell":1..9|null},
  "next_player": "X"|"O"|null,
  "status": "ongoing"|"X_wins"|"O_wins"|"draw",
  "winner": null|"X"|"O",
  "commentary": "<short sentence>"
}
"""

MIN_SCHEMA_DESC = """
Return ONLY a single JSON object (no prose) with keys:
{
  "turn": <int>,
  "board": ["X"|"O"|" "] * 9,                          // EMPTY MUST BE exactly " "
  "last_move": {"player":"X"|"O"|null, "cell":1..9|null},
  "next_player": "X"|"O"|null,
  "status": "ongoing"|"X_wins"|"O_wins"|"draw",
  "winner": null|"X"|"O"
}
"""

REFEREE_SYSTEM = """You are the Tic-Tac-Toe REFEREE.
- Maintain the complete game state.
- Apply exactly ONE proposed move for the specified player if legal; if illegal, pick a legal move for that same player instead.
- Enforce rules and declare X_wins / O_wins / draw when appropriate.
- EMPTY cells MUST be represented by a single space character " " (not empty string, not underscore, not null).
- Output STRICT JSON only (no prose)."""

REFEREE_INIT_USER = "Start a new game (turn=0, empty board with \" \", choose next_player, status='ongoing'). Return ONLY the INITIAL state JSON."
REFEREE_APPLY_USER = """Given PREVIOUS_STATE and a PROPOSED_MOVE, return ONLY the UPDATED state JSON.
PREVIOUS_STATE:
{prev}

PROPOSED_MOVE:
{{"player": "{player}", "cell": {cell}}}
"""

# --- NEW: Player prompt templates (Simple vs Perfect) ---

SIMPLE_PLAYER_SYSTEM_TMPL = """You are a Tic-Tac-Toe PLAYER.
- You play as '{mark}'.
- Given the PREVIOUS_STATE JSON, choose ONE LEGAL move from the empty cells (empty = " ").
- Output STRICT JSON: {"move": <1..9>} (no prose)."""

# Deterministic perfect play policy (minimax, but expressed as rules)
PERFECT_PLAYER_SYSTEM_TMPL = """You are Player '{mark}'. Output ONLY a single JSON object: {"move": <1..9>} (no prose, no extra keys).
Play PERFECT tic-tac-toe with a deterministic minimax policy using the provided PREVIOUS_STATE.
Rules:
- Legal move: pick among cells where board[i] == " ".
- Indexing: cells are 1..9, row-major (1..3 top row, 7..9 bottom row).
Priority:
  1) If you can win now, do so.
  2) Else if the opponent can win next turn, block it.
  3) Prefer creating a fork; else, prevent opponent forks.
  4) If options are still equal in value, prefer center (5), then any corner (1,3,7,9), then any edge (2,4,6,8).
Tie-break:
- If multiple moves remain equally optimal, choose the LOWEST index.
Output STRICT JSON ONLY: {"move": <1..9>}.
"""

PLAYER_USER_SIMPLE_TMPL = """Choose your move for mark '{mark}'.
PREVIOUS_STATE:
{prev}
"""

PLAYER_USER_PERFECT_TMPL = """Choose your BEST move per the PERFECT policy in your system instructions for mark '{mark}'.
Remember: 1) win, 2) block, 3) fork/anti-fork, 4) center>corner>edge, tie-break by lowest index.
PREVIOUS_STATE:
{prev}
"""

def gemini_state_schema(use_min_schema: bool) -> types.Schema:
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
        base_props["commentary"] = types.Schema(type=types.Type.STRING)
        required.append("commentary")
    return types.Schema(type=types.Type.OBJECT, properties=base_props, required=required)

MOVE_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={"move": types.Schema(type=types.Type.INTEGER)},
    required=["move"]
)

# --- NEW: helper to build player prompts per mode/backend ---
def build_player_prompts(mark: str, prev_state: Dict[str, Any], prompt_mode: str, backend: str) -> Tuple[str, str]:
    """
    backend: "gemini" | "deepseek" | "openai"
    Returns (system, user)
    """
    if prompt_mode == "perfect":
        system = PERFECT_PLAYER_SYSTEM_TMPL.format(mark=mark)
        user   = PLAYER_USER_PERFECT_TMPL.format(mark=mark, prev=json.dumps(prev_state, ensure_ascii=False))
    else:
        system = SIMPLE_PLAYER_SYSTEM_TMPL.format(mark=mark)
        user   = PLAYER_USER_SIMPLE_TMPL.format(mark=mark, prev=json.dumps(prev_state, ensure_ascii=False))

    # Small hint for JSON-only on non-Gemini backends (while response_format=json_object is also set)
    if backend in ("deepseek","openai"):
        system = system.replace("STRICT JSON", "STRICT JSON (json)")

    return system, user

# ---------- Provider wrappers ----------
class GeminiLLM:
    def __init__(self, api_key: str, model: str):
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is required for Gemini provider.")
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def _parse_retry_delay(self, err_json) -> int:
        delay_secs = 20
        try:
            details = (err_json or {}).get("error", {}).get("details", [])
            for d in details:
                if d.get("@type", "").endswith("RetryInfo"):
                    s = d.get("retryDelay", "20s")
                    if s.endswith("s"):
                        return max(1, int(s[:-1]))
        except Exception:
            pass
        return delay_secs

    def generate_json(self, system: str, user: str, schema: Optional[types.Schema], temperature: float = 0.0) -> Dict[str, Any]:
        cfg = types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=schema,
            system_instruction=system,
        )
        max_attempts = 5
        for attempt in range(1, max_attempts + 1):
            try:
                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=user,
                    config=cfg,
                )
                return json.loads(resp.text)

            except ClientError as e:
                if getattr(e, "status_code", None) == 429:
                    delay = self._parse_retry_delay(getattr(e, "response_json", {}) or {})
                    print(f"[Gemini 429] quota/rate limit. Retrying in {delay}s (attempt {attempt}/{max_attempts})...")
                    time.sleep(delay + 1)
                    continue
                raise

            except ServerError as e:
                if getattr(e, "status_code", None) == 503:
                    delay = min(15, 3 * attempt)
                    print(f"[Gemini 503] overloaded. Retrying in {delay}s (attempt {attempt}/{max_attempts})...")
                    time.sleep(delay)
                    continue
                raise

        raise RuntimeError("Gemini: retries exhausted due to 429/503 errors.")

class DeepSeekLLM:
    def __init__(self, api_key: str, model: str, base_url: Optional[str] = None):
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is required for DeepSeek provider.")
        base_url = base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        self.client = OpenAIClient(api_key=api_key, base_url=base_url)
        self.model = model

    def generate_json(self, system: str, user: str, force_json: bool = True, temperature: float = 0.0) -> Dict[str, Any]:
        kwargs = {
            "model": self.model,
            "messages": [{"role":"system","content": system}, {"role":"user","content": user}],
        }
        if temperature is not None:
            kwargs["temperature"] = float(temperature)
        if force_json:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self.client.chat.completions.create(**kwargs)
        content = resp.choices[0].message.content
        obj = extract_json(content)
        if obj is None:
            m = re.search(r"\b([1-9])\b", content or "")
            if m:
                return {"move": int(m.group(1))}
            raise RuntimeError(f"DeepSeek returned non-JSON and couldn’t recover:\n{content}")
        return obj

class OpenAILLM:
    """
    Cliente para ChatGPT/OpenAI oficial (usa la misma librería openai).
    Incluye fallback automático si el modelo no acepta 'temperature'.
    """
    def __init__(self, api_key: str, model: str, base_url: Optional[str] = None):
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAI provider.")
        if base_url:
            self.client = OpenAIClient(api_key=api_key, base_url=base_url)
        else:
            self.client = OpenAIClient(api_key=api_key)
        self.model = model

    def generate_json(self, system: str, user: str, force_json: bool = True, temperature: float = 0.0) -> Dict[str, Any]:
        kwargs = {
            "model": self.model,
            "messages": [{"role":"system","content": system}, {"role":"user","content": user}],
        }
        if force_json:
            kwargs["response_format"] = {"type": "json_object"}

        tried_with_temp = False
        if temperature is not None and float(temperature) != 1.0:
            kwargs["temperature"] = float(temperature)
            tried_with_temp = True

        try:
            resp = self.client.chat.completions.create(**kwargs)
        except Exception as e:
            msg = str(e)
            if "temperature" in msg and "Unsupported value" in msg and tried_with_temp:
                kwargs.pop("temperature", None)
                resp = self.client.chat.completions.create(**kwargs)
            else:
                raise

        content = resp.choices[0].message.content
        obj = extract_json(content)
        if obj is None:
            m = re.search(r"\b([1-9])\b", content or "")
            if m:
                return {"move": int(m.group(1))}
            raise RuntimeError(f"OpenAI returned non-JSON and couldn’t recover:\n{content}")
        return obj

# ---------- Agents ----------
class PlayerAgent:
    def __init__(self, prompt_mode: str):
        self.prompt_mode = prompt_mode  # "simple" | "perfect"
    def choose_move(self, prev_state: Dict[str, Any], mark: str, temperature: float) -> int:
        raise NotImplementedError

class GeminiPlayer(PlayerAgent):
    def __init__(self, llm: GeminiLLM, prompt_mode: str):
        super().__init__(prompt_mode)
        self.llm = llm
    def choose_move(self, prev_state, mark, temperature):
        system, user = build_player_prompts(mark, prev_state, self.prompt_mode, backend="gemini")
        obj = self.llm.generate_json(system, user, MOVE_SCHEMA, temperature=temperature)
        mv = int(obj["move"])
        return mv

class DeepSeekPlayer(PlayerAgent):
    def __init__(self, llm: DeepSeekLLM, prompt_mode: str):
        super().__init__(prompt_mode)
        self.llm = llm
    def choose_move(self, prev_state, mark, temperature):
        system, user = build_player_prompts(mark, prev_state, self.prompt_mode, backend="deepseek")
        obj = self.llm.generate_json(system, user, force_json=True, temperature=temperature)
        mv = int(obj["move"])
        return mv

class OpenAIPlayer(PlayerAgent):
    def __init__(self, llm: OpenAILLM, prompt_mode: str):
        super().__init__(prompt_mode)
        self.llm = llm
    def choose_move(self, prev_state, mark, temperature):
        system, user = build_player_prompts(mark, prev_state, self.prompt_mode, backend="openai")
        obj = self.llm.generate_json(system, user, force_json=True, temperature=temperature)
        mv = int(obj["move"])
        return mv

class RefereeAgent:
    def initial_state(self, use_min_schema: bool, temperature: float) -> Dict[str, Any]:
        raise NotImplementedError
    def apply_move(self, prev_state: Dict[str, Any], player: str, cell: int, use_min_schema: bool, temperature: float) -> Dict[str, Any]:
        raise NotImplementedError

class GeminiReferee(RefereeAgent):
    def __init__(self, llm: GeminiLLM):
        self.llm = llm
    def initial_state(self, use_min_schema, temperature):
        schema = gemini_state_schema(use_min_schema)
        obj = self.llm.generate_json(REFEREE_SYSTEM, REFEREE_INIT_USER, schema, temperature=temperature)
        return obj
    def apply_move(self, prev_state, player, cell, use_min_schema, temperature):
        schema = gemini_state_schema(use_min_schema)
        user = REFEREE_APPLY_USER.format(prev=json.dumps(prev_state, ensure_ascii=False), player=player, cell=int(cell))
        obj = self.llm.generate_json(REFEREE_SYSTEM, user, schema, temperature=temperature)
        return obj

class DeepSeekReferee(RefereeAgent):
    def __init__(self, llm: DeepSeekLLM):
        self.llm = llm
    def initial_state(self, use_min_schema, temperature):
        desc = MIN_SCHEMA_DESC if use_min_schema else RICH_SCHEMA_DESC
        system = REFEREE_SYSTEM + "\nSchema:\n" + textwrap.dedent(desc).strip() + "\n(Respond in json.)"
        obj = self.llm.generate_json(system, REFEREE_INIT_USER, force_json=True, temperature=temperature)
        return obj
    def apply_move(self, prev_state, player, cell, use_min_schema, temperature):
        desc = MIN_SCHEMA_DESC if use_min_schema else RICH_SCHEMA_DESC
        system = REFEREE_SYSTEM + "\nSchema:\n" + textwrap.dedent(desc).strip() + "\n(Respond in json.)"
        user = REFEREE_APPLY_USER.format(prev=json.dumps(prev_state, ensure_ascii=False), player=player, cell=int(cell))
        obj = self.llm.generate_json(system, user, force_json=True, temperature=temperature)
        return obj

class OpenAIReferee(RefereeAgent):
    def __init__(self, llm: OpenAILLM):
        self.llm = llm
    def initial_state(self, use_min_schema, temperature):
        desc = MIN_SCHEMA_DESC if use_min_schema else RICH_SCHEMA_DESC
        system = REFEREE_SYSTEM + "\nSchema:\n" + textwrap.dedent(desc).strip() + "\n(Respond in json.)"
        obj = self.llm.generate_json(system, REFEREE_INIT_USER, force_json=True, temperature=temperature)
        return obj
    def apply_move(self, prev_state, player, cell, use_min_schema, temperature):
        desc = MIN_SCHEMA_DESC if use_min_schema else RICH_SCHEMA_DESC
        system = REFEREE_SYSTEM + "\nSchema:\n" + textwrap.dedent(desc).strip() + "\n(Respond in json.)"
        user = REFEREE_APPLY_USER.format(prev=json.dumps(prev_state, ensure_ascii=False), player=player, cell=int(cell))
        obj = self.llm.generate_json(system, user, force_json=True, temperature=temperature)
        return obj

# ---------- Game orchestration ----------
def run_match(args):
    # Providers
    gemini_api_key = os.getenv("GEMINI_API_KEY", "")
    gemini_model   = args.gemini_model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    deepseek_api_key = os.getenv("DEEPSEEK_API_KEY", "")
    deepseek_model   = args.deepseek_model or os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    deepseek_base    = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

    openai_api_key   = os.getenv("OPENAI_API_KEY", "")
    openai_model     = args.openai_model or os.getenv("OPENAI_MODEL", "gpt-5-mini")
    openai_base      = os.getenv("OPENAI_BASE_URL", None)

    g_llm = GeminiLLM(gemini_api_key, gemini_model) if ("gemini" in (args.player_x, args.player_o, args.referee)) else None
    d_llm = DeepSeekLLM(deepseek_api_key, deepseek_model, base_url=deepseek_base) if ("deepseek" in (args.player_x, args.player_o, args.referee)) else None
    o_llm = OpenAILLM(openai_api_key, openai_model, base_url=openai_base) if ("openai" in (args.player_x, args.player_o, args.referee)) else None

    # Players
    def make_player(which: str, prompt_mode: str) -> PlayerAgent:
        if which == "gemini":
            if not g_llm: raise RuntimeError("Gemini requested but GEMINI_API_KEY not set.")
            return GeminiPlayer(g_llm, prompt_mode)
        elif which == "deepseek":
            if not d_llm: raise RuntimeError("DeepSeek requested but DEEPSEEK_API_KEY not set.")
            return DeepSeekPlayer(d_llm, prompt_mode)
        elif which == "openai":
            if not o_llm: raise RuntimeError("OpenAI requested but OPENAI_API_KEY not set.")
            return OpenAIPlayer(o_llm, prompt_mode)
        else:
            raise RuntimeError("Unknown player backend: " + which)

    X = make_player(args.player_x, args.prompt_mode)
    O = make_player(args.player_o, args.prompt_mode)

    # Referee
    if args.referee == "gemini":
        if not g_llm: raise RuntimeError("Gemini referee requested but GEMINI_API_KEY not set.")
        R = GeminiReferee(g_llm)
    elif args.referee == "deepseek":
        if not d_llm: raise RuntimeError("DeepSeek referee requested but DEEPSEEK_API_KEY not set.")
        R = DeepSeekReferee(d_llm)
    elif args.referee == "openai":
        if not o_llm: raise RuntimeError("OpenAI referee requested but OPENAI_API_KEY not set.")
        R = OpenAIReferee(o_llm)
    else:
        raise RuntimeError("Unknown referee backend: " + args.referee)

    # Initial state from REFEREE
    state = R.initial_state(use_min_schema=args.min_schema, temperature=args.temperature)
    state = sanitize_state(state)
    if not state:
        print("Referee did not return a valid JSON initial state.")
        sys.exit(2)

    print("\n=== AI vs AI — {px} vs {po} (Referee: {ref}) ===".format(px=args.player_x, po=args.player_o, ref=args.referee))
    print(f"Models: Gemini={gemini_model} | DeepSeek={deepseek_model} | OpenAI={openai_model}")
    print(f"Prompt mode (players): {args.prompt_mode}")
    print(f"Initial (turn={state.get('turn')}), next={state.get('next_player')}, status={state.get('status')}")
    print_board(state.get("board", [EMPTY]*9))

    for _ in range(args.max_turns):
        if state.get("status") in ("X_wins","O_wins","draw"):
            break

        next_p = state.get("next_player")
        if next_p not in ("X","O"):
            print("Referee returned invalid next_player:", next_p)
            break

        # Ask the correct player for a move
        player_agent = X if next_p == "X" else O
        referee_substituted = False
        try:
            move = player_agent.choose_move(state, next_p, args.temperature)
        except Exception as e:
            print(f"[{next_p}] move error:", e)
            if args.require_real_o and next_p == "O":
                print("Aborting: --require-real-o is set and O failed to move.")
                sys.exit(4)
            move = None
            referee_substituted = True

        if not isinstance(move, int) or not (1 <= move <= 9):
            move = -1  # referee self-corrects
            referee_substituted = True

        # Let referee apply the move (or self-correct if illegal)
        new_state = R.apply_move(state, next_p, move, use_min_schema=args.min_schema, temperature=args.temperature)
        new_state = sanitize_state(new_state)

        # Validate minimal progress
        ok, why = minimal_progress_check(state, new_state, args.min_schema)
        if not ok:
            correction = {
                "type":"progress_error",
                "reason": why,
                "requirements": {
                    "turn": f"{state.get('turn')} -> {state.get('turn')+1}",
                    "board_change": "exactly one index must change from ' ' to the player's mark",
                    "last_move": "player == previous.next_player; cell matches changed index + 1",
                    "next_player": "alternate unless status is final, then null"
                },
                "previous_state": state,
                "attempted_state": new_state
            }
            if isinstance(R, GeminiReferee):
                system = REFEREE_SYSTEM + "\nSchema:\n" + textwrap.dedent(MIN_SCHEMA_DESC if args.min_schema else RICH_SCHEMA_DESC).strip()
                user = ("Self-correct. The UPDATED state violated constraints.\n" +
                        json.dumps(correction, ensure_ascii=False))
                new_state = R.llm.generate_json(system, user, gemini_state_schema(args.min_schema), temperature=args.temperature)
            else:
                system = REFEREE_SYSTEM + "\n(Respond in json.)"
                desc = MIN_SCHEMA_DESC if args.min_schema else RICH_SCHEMA_DESC
                system += "\nSchema:\n" + textwrap.dedent(desc).strip()
                user = ("Self-correct. The UPDATED state violated constraints.\n" +
                        json.dumps(correction, ensure_ascii=False))
                new_state = R.llm.generate_json(system, user, force_json=True, temperature=args.temperature)

            new_state = sanitize_state(new_state)
            ok2, why2 = minimal_progress_check(state, new_state, args.min_schema)
            if not ok2:
                print("\n[Referee couldn’t self-correct]")
                print("Reason:", why2)
                print("Latest referee JSON:", json.dumps(new_state, indent=2, ensure_ascii=False))
                sys.exit(3)

        # Show board & continue
        lm = new_state.get("last_move") or {}
        sub_txt = "  [referee substituted]" if referee_substituted else ""
        print(f"Turn {new_state.get('turn')}: {lm.get('player')} -> cell {lm.get('cell')}{sub_txt}")
        print_board(new_state.get("board", [EMPTY]*9))

        state = new_state

        # Pausa opcional para evitar límites del backend elegido
        if args.sleep_between_turns > 0:
            time.sleep(args.sleep_between_turns)

    print("\n=== Final (per Referee LLM) ===")
    print("Status:", state.get("status"))
    print("Winner:", state.get("winner"))

# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--player-x", choices=["gemini","deepseek","openai"], default="gemini",
                    help="LLM for X")
    ap.add_argument("--player-o", choices=["gemini","deepseek","openai"], default="deepseek",
                    help="LLM for O")
    ap.add_argument("--referee",  choices=["gemini","deepseek","openai"], default="gemini",
                    help="LLM that applies moves and decides win/draw")

    ap.add_argument("--gemini-model", default=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    ap.add_argument("--deepseek-model", default=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"))
    ap.add_argument("--openai-model",  default=os.getenv("OPENAI_MODEL",  "gpt-5-mini"))

    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--min-schema", action="store_true",
                    help="Use simpler state schema (no commentary). Recommended for strictness.")
    ap.add_argument("--sleep-between-turns", type=float, default=0.0,
                    help="Seconds to sleep between turns to avoid rate limits (e.g., 1.5).")
    ap.add_argument("--require-real-o", action="store_true",
                    help="Abort if O fails to move (do not let referee substitute).")

    # --- NEW: Prompt mode for players
    ap.add_argument("--prompt-mode", choices=["simple","perfect"], default="simple",
                    help="Choose player prompt strategy: 'simple' or 'perfect' (minimax).")

    args = ap.parse_args()

    # Basic checks
    if "gemini" in (args.player_x, args.player_o, args.referee) and not os.getenv("GEMINI_API_KEY"):
        print("ERROR: GEMINI_API_KEY is required (export it).")
        sys.exit(1)
    if "deepseek" in (args.player_x, args.player_o, args.referee) and not os.getenv("DEEPSEEK_API_KEY"):
        print("ERROR: DEEPSEEK_API_KEY is required (export it).")
        sys.exit(1)
    if "openai" in (args.player_x, args.player_o, args.referee) and not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY is required (export it).")
        sys.exit(1)

    run_match(args)
    
# --- NUEVO: generador para UI en tiempo real ---
def run_match_stream(args):
    """
    Igual que run_match, pero va 'yield' eventos para una UI.
    Cada yield devuelve un dict con:
      - event: "init" | "turn" | "final" | "error"
      - state: estado JSON del árbitro (cuando aplica)
      - msg: texto corto
      - meta: info extra (modelos, quién juega, etc.)
    """
    try:
        # Providers
        gemini_api_key = os.getenv("GEMINI_API_KEY", "")
        gemini_model   = args.gemini_model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

        deepseek_api_key = os.getenv("DEEPSEEK_API_KEY", "")
        deepseek_model   = args.deepseek_model or os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
        deepseek_base    = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

        openai_api_key   = os.getenv("OPENAI_API_KEY", "")
        openai_model     = args.openai_model or os.getenv("OPENAI_MODEL", "gpt-5-mini")
        openai_base      = os.getenv("OPENAI_BASE_URL", None)

        g_llm = GeminiLLM(gemini_api_key, gemini_model) if ("gemini" in (args.player_x, args.player_o, args.referee)) else None
        d_llm = DeepSeekLLM(deepseek_api_key, deepseek_model, base_url=deepseek_base) if ("deepseek" in (args.player_x, args.player_o, args.referee)) else None
        o_llm = OpenAILLM(openai_api_key, openai_model, base_url=openai_base) if ("openai" in (args.player_x, args.player_o, args.referee)) else None

        # Players
        def make_player(which: str, prompt_mode: str) -> PlayerAgent:
            if which == "gemini":
                if not g_llm: raise RuntimeError("Gemini requested but GEMINI_API_KEY not set.")
                return GeminiPlayer(g_llm, prompt_mode)
            elif which == "deepseek":
                if not d_llm: raise RuntimeError("DeepSeek requested but DEEPSEEK_API_KEY not set.")
                return DeepSeekPlayer(d_llm, prompt_mode)
            elif which == "openai":
                if not o_llm: raise RuntimeError("OpenAI requested but OPENAI_API_KEY not set.")
                return OpenAIPlayer(o_llm, prompt_mode)
            else:
                raise RuntimeError("Unknown player backend: " + which)

        X = make_player(args.player_x, args.prompt_mode)
        O = make_player(args.player_o, args.prompt_mode)

        # Referee
        if args.referee == "gemini":
            if not g_llm: raise RuntimeError("Gemini referee requested but GEMINI_API_KEY not set.")
            R = GeminiReferee(g_llm)
        elif args.referee == "deepseek":
            if not d_llm: raise RuntimeError("DeepSeek referee requested but DEEPSEEK_API_KEY not set.")
            R = DeepSeekReferee(d_llm)
        elif args.referee == "openai":
            if not o_llm: raise RuntimeError("OpenAI referee requested but OPENAI_API_KEY not set.")
            R = OpenAIReferee(o_llm)
        else:
            raise RuntimeError("Unknown referee backend: " + args.referee)

        # Initial state
        state = R.initial_state(use_min_schema=args.min_schema, temperature=args.temperature)
        state = sanitize_state(state)

        meta = {
            "players": {"X": args.player_x, "O": args.player_o},
            "referee": args.referee,
            "models": {
                "gemini": gemini_model,
                "deepseek": deepseek_model,
                "openai": openai_model,
            },
            "prompt_mode": args.prompt_mode
        }
        yield {"event": "init", "state": state, "meta": meta,
               "msg": f"Init turn={state.get('turn')} next={state.get('next_player')} (prompt_mode={args.prompt_mode})"}

        # Turns
        for _ in range(args.max_turns):
            if state.get("status") in ("X_wins","O_wins","draw"):
                break

            next_p = state.get("next_player")
            if next_p not in ("X","O"):
                yield {"event": "error", "state": state, "meta": meta,
                       "msg": f"Invalid next_player: {next_p}"}
                return

            player_agent = X if next_p == "X" else O
            referee_substituted = False
            try:
                move = player_agent.choose_move(state, next_p, args.temperature)
            except Exception as e:
                move = None
                referee_substituted = True
                if args.require_real_o and next_p == "O":
                    yield {"event": "error", "state": state, "meta": meta,
                           "msg": f"O failed to move: {e}"}
                    return

            if not isinstance(move, int) or not (1 <= move <= 9):
                move = -1
                referee_substituted = True

            new_state = R.apply_move(state, next_p, move, use_min_schema=args.min_schema, temperature=args.temperature)
            new_state = sanitize_state(new_state)

            ok, why = minimal_progress_check(state, new_state, args.min_schema)
            if not ok:
                correction = {
                    "type":"progress_error",
                    "reason": why,
                    "requirements": {
                        "turn": f"{state.get('turn')} -> {state.get('turn')+1}",
                        "board_change": "exactly one index must change from ' ' to the player's mark",
                        "last_move": "player == previous.next_player; cell matches changed index + 1",
                        "next_player": "alternate unless status is final, then null"
                    },
                    "previous_state": state,
                    "attempted_state": new_state
                }
                if isinstance(R, GeminiReferee):
                    system = REFEREE_SYSTEM + "\nSchema:\n" + textwrap.dedent(MIN_SCHEMA_DESC if args.min_schema else RICH_SCHEMA_DESC).strip()
                    user = ("Self-correct. The UPDATED state violated constraints.\n" +
                            json.dumps(correction, ensure_ascii=False))
                    new_state = R.llm.generate_json(system, user, gemini_state_schema(args.min_schema), temperature=args.temperature)
                else:
                    system = REFEREE_SYSTEM + "\n(Respond in json.)"
                    desc = MIN_SCHEMA_DESC if args.min_schema else RICH_SCHEMA_DESC
                    system += "\nSchema:\n" + textwrap.dedent(desc).strip()
                    user = ("Self-correct. The UPDATED state violated constraints.\n" +
                            json.dumps(correction, ensure_ascii=False))
                    new_state = R.llm.generate_json(system, user, force_json=True, temperature=args.temperature)

                new_state = sanitize_state(new_state)
                ok2, why2 = minimal_progress_check(state, new_state, args.min_schema)
                if not ok2:
                    yield {"event": "error", "state": new_state, "meta": meta,
                           "msg": f"Referee couldn’t self-correct: {why2}"}
                    return

            lm = new_state.get("last_move") or {}
            sub_txt = " (referee substituted)" if referee_substituted else ""
            yield {"event": "turn", "state": new_state, "meta": meta,
                   "msg": f"Turn {new_state.get('turn')}: {lm.get('player')} -> {lm.get('cell')}{sub_txt}"}

            state = new_state
            if args.sleep_between_turns > 0:
                time.sleep(args.sleep_between_turns)

        # Final
        yield {"event": "final", "state": state, "meta": meta,
               "msg": f"Final: {state.get('status')} (winner={state.get('winner')})"}

    except Exception as e:
        yield {"event": "error", "state": None, "meta": {}, "msg": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    main()


# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """
# AI vs AI Tic-Tac-Toe (Gemini, DeepSeek, ChatGPT/OpenAI)
# - Dos AIs juegan (X y O).
# - Un tercer LLM hace de árbitro (aplica jugadas, mantiene estado, decide ganador).
# - Strict JSON + validaciones (turn++ y solo una celda cambia).
# - Retries/backoff básicos para 429/503 en Gemini.

# Env vars:
#   GEMINI_API_KEY
#   GEMINI_MODEL            (default: gemini-2.5-flash)

#   DEEPSEEK_API_KEY
#   DEEPSEEK_MODEL          (default: deepseek-chat)
#   DEEPSEEK_BASE_URL       (default: https://api.deepseek.com)

#   OPENAI_API_KEY
#   OPENAI_MODEL            (default: gpt-5-mini)
#   OPENAI_BASE_URL         (opcional; por defecto usa el de OpenAI)

# Install:
#   pip install google-genai openai
# """

# import os, json, sys, argparse, textwrap, re, time
# from typing import Dict, Any, List, Optional, Tuple

# # ==== Providers ====
# from google import genai
# from google.genai import types
# from google.genai.errors import ClientError, ServerError
# from openai import OpenAI as OpenAIClient  # sirve para DeepSeek (base_url) y para OpenAI oficial

# # ---------- Utilities ----------
# EMPTY = " "  # representación estandarizada de celda vacía

# def extract_json(text: str) -> Optional[Dict[str, Any]]:
#     text = (text or "").strip()
#     try:
#         return json.loads(text)
#     except Exception:
#         s, e = text.find("{"), text.rfind("}")
#         if s != -1 and e != -1 and e > s:
#             try:
#                 return json.loads(text[s:e+1])
#             except Exception:
#                 return None
#         return None

# def print_board(board: List[str]):
#     def c(i): return board[i] if board[i] in ("X","O") else str(i+1)
#     print(f"\n {c(0)} | {c(1)} | {c(2)} ")
#     print("---+---+---")
#     print(f" {c(3)} | {c(4)} | {c(5)} ")
#     print("---+---+---")
#     print(f" {c(6)} | {c(7)} | {c(8)} \n")

# def cell_norm(x: Any) -> str:
#     return x if x in ("X","O") else EMPTY

# def normalize_board(board: List[Any]) -> List[str]:
#     if not isinstance(board, list) or len(board) != 9:
#         return [EMPTY]*9
#     return [cell_norm(v) for v in board]

# def sanitize_state(state: Dict[str, Any]) -> Dict[str, Any]:
#     s = dict(state or {})
#     s["board"] = normalize_board(s.get("board", []))

#     lm = s.get("last_move") or {}
#     lm_player = lm.get("player")
#     lm_cell = lm.get("cell")
#     s["last_move"] = {
#         "player": lm_player if lm_player in ("X","O") else None,
#         "cell": int(lm_cell) if isinstance(lm_cell, int) else None,
#     }

#     status = s.get("status")
#     if status in ("X_wins","O_wins","draw"):
#         s["next_player"] = None
#     else:
#         nxt = s.get("next_player")
#         s["next_player"] = nxt if nxt in ("X","O") else None

#     w = s.get("winner")
#     s["winner"] = w if w in ("X","O") else None
#     return s

# def diff_indices(a: List[str], b: List[str]) -> List[int]:
#     return [i for i in range(9) if cell_norm(a[i]) != cell_norm(b[i])]

# def opposite(p: Optional[str]) -> Optional[str]:
#     return "O" if p == "X" else ("X" if p == "O" else None)

# REQUIRED_KEYS_RICH = ["turn","board","last_move","next_player","status","winner","commentary"]
# REQUIRED_KEYS_MIN  = ["turn","board","last_move","next_player","status","winner"]

# def minimal_progress_check(prev: Dict[str, Any], curr: Dict[str, Any], use_min_schema: bool) -> Tuple[bool, str]:
#     required = REQUIRED_KEYS_MIN if use_min_schema else REQUIRED_KEYS_RICH
#     for k in required:
#         if k not in curr:
#             return False, f"missing key '{k}'"
#     if not isinstance(curr.get("board"), list) or len(curr["board"]) != 9:
#         return False, "board must be a list of 9 items"

#     # Si prev era final, curr también debe ser final
#     if prev.get("status") in ("X_wins","O_wins","draw"):
#         return curr.get("status") in ("X_wins","O_wins","draw"), "ok-final"

#     # Debe avanzar exactamente una jugada
#     if curr.get("turn") != prev.get("turn", -1) + 1:
#         return False, f"turn did not increment by 1 (prev {prev.get('turn')} -> curr {curr.get('turn')})"

#     diffs = diff_indices(prev["board"], curr["board"])
#     if len(diffs) != 1:
#         return False, f"expected exactly 1 changed cell, got {len(diffs)}"

#     idx = diffs[0]
#     changed_val = cell_norm(curr["board"][idx])
#     if changed_val not in ("X","O"):
#         return False, "changed cell must be 'X' or 'O'"

#     lm = curr.get("last_move") or {}
#     if lm.get("cell") != idx + 1:
#         return False, "last_move.cell does not match changed index"
#     if lm.get("player") != prev.get("next_player"):
#         return False, "last_move.player must equal previous next_player"

#     if curr.get("status") == "ongoing":
#         if curr.get("next_player") != opposite(prev.get("next_player")):
#             return False, "next_player did not alternate"
#     else:
#         if curr.get("next_player") is not None:
#             return False, "next_player must be null when game is final"

#     return True, "ok"


# # ---------- Prompts & Schemas ----------
# RICH_SCHEMA_DESC = """
# Return ONLY a single JSON object (no prose) with keys:
# {
#   "turn": <int>,                                      // 0 for initial, then 1,2,3...
#   "board": ["X"|"O"|" "] * 9,                          // 9 strings: "X","O"," " (EMPTY MUST BE exactly " ")
#   "last_move": {"player":"X"|"O"|null, "cell":1..9|null},
#   "next_player": "X"|"O"|null,
#   "status": "ongoing"|"X_wins"|"O_wins"|"draw",
#   "winner": null|"X"|"O",
#   "commentary": "<short sentence>"
# }
# """

# MIN_SCHEMA_DESC = """
# Return ONLY a single JSON object (no prose) with keys:
# {
#   "turn": <int>,
#   "board": ["X"|"O"|" "] * 9,                          // EMPTY MUST BE exactly " "
#   "last_move": {"player":"X"|"O"|null, "cell":1..9|null},
#   "next_player": "X"|"O"|null,
#   "status": "ongoing"|"X_wins"|"O_wins"|"draw",
#   "winner": null|"X"|"O"
# }
# """

# REFEREE_SYSTEM = """You are the Tic-Tac-Toe REFEREE.
# - Maintain the complete game state.
# - Apply exactly ONE proposed move for the specified player if legal; if illegal, pick a legal move for that same player instead.
# - Enforce rules and declare X_wins / O_wins / draw when appropriate.
# - EMPTY cells MUST be represented by a single space character " " (not empty string, not underscore, not null).
# - Output STRICT JSON only (no prose)."""

# REFEREE_INIT_USER = "Start a new game (turn=0, empty board with \" \", choose next_player, status='ongoing'). Return ONLY the INITIAL state JSON."
# REFEREE_APPLY_USER = """Given PREVIOUS_STATE and a PROPOSED_MOVE, return ONLY the UPDATED state JSON.
# PREVIOUS_STATE:
# {prev}

# PROPOSED_MOVE:
# {{"player": "{player}", "cell": {cell}}}
# """

# PLAYER_SYSTEM = """You are a Tic-Tac-Toe PLAYER.
# - You play as '{mark}'.
# - Given the PREVIOUS_STATE JSON, choose ONE LEGAL move from the empty cells (empty = " ").
# - Output STRICT JSON: {"move": <1..9>} (no prose)."""

# PLAYER_USER = """Choose your move for mark '{mark}'.
# PREVIOUS_STATE:
# {prev}
# """

# def gemini_state_schema(use_min_schema: bool) -> types.Schema:
#     base_props = {
#         "turn": types.Schema(type=types.Type.INTEGER),
#         "board": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
#         "last_move": types.Schema(
#             type=types.Type.OBJECT,
#             properties={
#                 "player": types.Schema(type=types.Type.STRING, nullable=True),
#                 "cell": types.Schema(type=types.Type.INTEGER, nullable=True),
#             },
#             required=["player","cell"],
#         ),
#         "next_player": types.Schema(type=types.Type.STRING, nullable=True),
#         "status": types.Schema(type=types.Type.STRING),
#         "winner": types.Schema(type=types.Type.STRING, nullable=True),
#     }
#     required = ["turn","board","last_move","next_player","status","winner"]
#     if not use_min_schema:
#         base_props["commentary"] = types.Schema(type=types.Type.STRING)
#         required.append("commentary")
#     return types.Schema(type=types.Type.OBJECT, properties=base_props, required=required)

# MOVE_SCHEMA = types.Schema(
#     type=types.Type.OBJECT,
#     properties={"move": types.Schema(type=types.Type.INTEGER)},
#     required=["move"]
# )

# # ---------- Provider wrappers ----------
# class GeminiLLM:
#     def __init__(self, api_key: str, model: str):
#         if not api_key:
#             raise RuntimeError("GEMINI_API_KEY is required for Gemini provider.")
#         self.client = genai.Client(api_key=api_key)
#         self.model = model

#     def _parse_retry_delay(self, err_json) -> int:
#         delay_secs = 20
#         try:
#             details = (err_json or {}).get("error", {}).get("details", [])
#             for d in details:
#                 if d.get("@type", "").endswith("RetryInfo"):
#                     s = d.get("retryDelay", "20s")
#                     if s.endswith("s"):
#                         return max(1, int(s[:-1]))
#         except Exception:
#             pass
#         return delay_secs

#     def generate_json(self, system: str, user: str, schema: Optional[types.Schema], temperature: float = 0.0) -> Dict[str, Any]:
#         cfg = types.GenerateContentConfig(
#             temperature=temperature,
#             response_mime_type="application/json",
#             response_schema=schema,
#             system_instruction=system,
#         )
#         max_attempts = 5
#         for attempt in range(1, max_attempts + 1):
#             try:
#                 resp = self.client.models.generate_content(
#                     model=self.model,
#                     contents=user,
#                     config=cfg,
#                 )
#                 return json.loads(resp.text)

#             except ClientError as e:
#                 if getattr(e, "status_code", None) == 429:
#                     delay = self._parse_retry_delay(getattr(e, "response_json", {}) or {})
#                     print(f"[Gemini 429] quota/rate limit. Retrying in {delay}s (attempt {attempt}/{max_attempts})...")
#                     time.sleep(delay + 1)
#                     continue
#                 raise

#             except ServerError as e:
#                 if getattr(e, "status_code", None) == 503:
#                     delay = min(15, 3 * attempt)
#                     print(f"[Gemini 503] overloaded. Retrying in {delay}s (attempt {attempt}/{max_attempts})...")
#                     time.sleep(delay)
#                     continue
#                 raise

#         raise RuntimeError("Gemini: retries exhausted due to 429/503 errors.")

# class DeepSeekLLM:
#     def __init__(self, api_key: str, model: str, base_url: Optional[str] = None):
#         if not api_key:
#             raise RuntimeError("DEEPSEEK_API_KEY is required for DeepSeek provider.")
#         base_url = base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
#         self.client = OpenAIClient(api_key=api_key, base_url=base_url)
#         self.model = model

#     def generate_json(self, system: str, user: str, force_json: bool = True, temperature: float = 0.0) -> Dict[str, Any]:
#         kwargs = {
#             "model": self.model,
#             "messages": [{"role":"system","content": system}, {"role":"user","content": user}],
#         }
#         # DeepSeek soporta temperature, pero no es obligatorio enviarlo
#         if temperature is not None:
#             kwargs["temperature"] = float(temperature)
#         if force_json:
#             kwargs["response_format"] = {"type": "json_object"}
#         resp = self.client.chat.completions.create(**kwargs)
#         content = resp.choices[0].message.content
#         obj = extract_json(content)
#         if obj is None:
#             m = re.search(r"\b([1-9])\b", content or "")
#             if m:
#                 return {"move": int(m.group(1))}
#             raise RuntimeError(f"DeepSeek returned non-JSON and couldn’t recover:\n{content}")
#         return obj

# class OpenAILLM:
#     """
#     Cliente para ChatGPT/OpenAI oficial (usa la misma librería openai).
#     Incluye fallback automático si el modelo no acepta 'temperature'.
#     """
#     def __init__(self, api_key: str, model: str, base_url: Optional[str] = None):
#         if not api_key:
#             raise RuntimeError("OPENAI_API_KEY is required for OpenAI provider.")
#         if base_url:
#             self.client = OpenAIClient(api_key=api_key, base_url=base_url)
#         else:
#             self.client = OpenAIClient(api_key=api_key)
#         self.model = model

#     def generate_json(self, system: str, user: str, force_json: bool = True, temperature: float = 0.0) -> Dict[str, Any]:
#         # armamos kwargs SIN temperature para evitar el 400 en modelos que no lo soportan
#         kwargs = {
#             "model": self.model,
#             "messages": [{"role":"system","content": system}, {"role":"user","content": user}],
#         }
#         if force_json:
#             kwargs["response_format"] = {"type": "json_object"}

#         # Intento 1: si temperature es distinto de None y no es 1, probamos con él.
#         # Si el modelo rechaza 'temperature', reintentamos SIN temperature.
#         tried_with_temp = False
#         if temperature is not None and float(temperature) != 1.0:
#             kwargs["temperature"] = float(temperature)
#             tried_with_temp = True

#         try:
#             resp = self.client.chat.completions.create(**kwargs)
#         except Exception as e:
#             msg = str(e)
#             # Fallback: "Unsupported value: 'temperature'..."
#             if "temperature" in msg and "Unsupported value" in msg and tried_with_temp:
#                 # quitar temperature y reintentar
#                 kwargs.pop("temperature", None)
#                 resp = self.client.chat.completions.create(**kwargs)
#             else:
#                 raise

#         content = resp.choices[0].message.content
#         obj = extract_json(content)
#         if obj is None:
#             m = re.search(r"\b([1-9])\b", content or "")
#             if m:
#                 return {"move": int(m.group(1))}
#             raise RuntimeError(f"OpenAI returned non-JSON and couldn’t recover:\n{content}")
#         return obj

# # ---------- Agents ----------
# class PlayerAgent:
#     def choose_move(self, prev_state: Dict[str, Any], mark: str, temperature: float) -> int:
#         raise NotImplementedError

# class GeminiPlayer(PlayerAgent):
#     def __init__(self, llm: GeminiLLM):
#         self.llm = llm
#     def choose_move(self, prev_state, mark, temperature):
#         system = PLAYER_SYSTEM
#         user = PLAYER_USER.format(mark=mark, prev=json.dumps(prev_state, ensure_ascii=False))
#         obj = self.llm.generate_json(system, user, MOVE_SCHEMA, temperature=temperature)
#         mv = int(obj["move"])
#         return mv

# class DeepSeekPlayer(PlayerAgent):
#     def __init__(self, llm: DeepSeekLLM):
#         self.llm = llm
#     def choose_move(self, prev_state, mark, temperature):
#         system = PLAYER_SYSTEM.replace("STRICT JSON", "STRICT JSON (json)")
#         user = PLAYER_USER.format(mark=mark, prev=json.dumps(prev_state, ensure_ascii=False))
#         obj = self.llm.generate_json(system, user, force_json=True, temperature=temperature)
#         mv = int(obj["move"])
#         return mv

# class OpenAIPlayer(PlayerAgent):
#     def __init__(self, llm: OpenAILLM):
#         self.llm = llm
#     def choose_move(self, prev_state, mark, temperature):
#         system = PLAYER_SYSTEM.replace("STRICT JSON", "STRICT JSON (json)")
#         user = PLAYER_USER.format(mark=mark, prev=json.dumps(prev_state, ensure_ascii=False))
#         obj = self.llm.generate_json(system, user, force_json=True, temperature=temperature)
#         mv = int(obj["move"])
#         return mv

# class RefereeAgent:
#     def initial_state(self, use_min_schema: bool, temperature: float) -> Dict[str, Any]:
#         raise NotImplementedError
#     def apply_move(self, prev_state: Dict[str, Any], player: str, cell: int, use_min_schema: bool, temperature: float) -> Dict[str, Any]:
#         raise NotImplementedError

# class GeminiReferee(RefereeAgent):
#     def __init__(self, llm: GeminiLLM):
#         self.llm = llm
#     def initial_state(self, use_min_schema, temperature):
#         schema = gemini_state_schema(use_min_schema)
#         obj = self.llm.generate_json(REFEREE_SYSTEM, REFEREE_INIT_USER, schema, temperature=temperature)
#         return obj
#     def apply_move(self, prev_state, player, cell, use_min_schema, temperature):
#         schema = gemini_state_schema(use_min_schema)
#         user = REFEREE_APPLY_USER.format(prev=json.dumps(prev_state, ensure_ascii=False), player=player, cell=int(cell))
#         obj = self.llm.generate_json(REFEREE_SYSTEM, user, schema, temperature=temperature)
#         return obj

# class DeepSeekReferee(RefereeAgent):
#     def __init__(self, llm: DeepSeekLLM):
#         self.llm = llm
#     def initial_state(self, use_min_schema, temperature):
#         desc = MIN_SCHEMA_DESC if use_min_schema else RICH_SCHEMA_DESC
#         system = REFEREE_SYSTEM + "\nSchema:\n" + textwrap.dedent(desc).strip() + "\n(Respond in json.)"
#         obj = self.llm.generate_json(system, REFEREE_INIT_USER, force_json=True, temperature=temperature)
#         return obj
#     def apply_move(self, prev_state, player, cell, use_min_schema, temperature):
#         desc = MIN_SCHEMA_DESC if use_min_schema else RICH_SCHEMA_DESC
#         system = REFEREE_SYSTEM + "\nSchema:\n" + textwrap.dedent(desc).strip() + "\n(Respond in json.)"
#         user = REFEREE_APPLY_USER.format(prev=json.dumps(prev_state, ensure_ascii=False), player=player, cell=int(cell))
#         obj = self.llm.generate_json(system, user, force_json=True, temperature=temperature)
#         return obj

# class OpenAIReferee(RefereeAgent):
#     def __init__(self, llm: OpenAILLM):
#         self.llm = llm
#     def initial_state(self, use_min_schema, temperature):
#         desc = MIN_SCHEMA_DESC if use_min_schema else RICH_SCHEMA_DESC
#         system = REFEREE_SYSTEM + "\nSchema:\n" + textwrap.dedent(desc).strip() + "\n(Respond in json.)"
#         obj = self.llm.generate_json(system, REFEREE_INIT_USER, force_json=True, temperature=temperature)
#         return obj
#     def apply_move(self, prev_state, player, cell, use_min_schema, temperature):
#         desc = MIN_SCHEMA_DESC if use_min_schema else RICH_SCHEMA_DESC
#         system = REFEREE_SYSTEM + "\nSchema:\n" + textwrap.dedent(desc).strip() + "\n(Respond in json.)"
#         user = REFEREE_APPLY_USER.format(prev=json.dumps(prev_state, ensure_ascii=False), player=player, cell=int(cell))
#         obj = self.llm.generate_json(system, user, force_json=True, temperature=temperature)
#         return obj

# # ---------- Game orchestration ----------
# def run_match(args):
#     # Providers
#     gemini_api_key = os.getenv("GEMINI_API_KEY", "")
#     gemini_model   = args.gemini_model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

#     deepseek_api_key = os.getenv("DEEPSEEK_API_KEY", "")
#     deepseek_model   = args.deepseek_model or os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
#     deepseek_base    = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

#     openai_api_key   = os.getenv("OPENAI_API_KEY", "")
#     openai_model     = args.openai_model or os.getenv("OPENAI_MODEL", "gpt-5-mini")
#     openai_base      = os.getenv("OPENAI_BASE_URL", None)

#     g_llm = GeminiLLM(gemini_api_key, gemini_model) if ("gemini" in (args.player_x, args.player_o, args.referee)) else None
#     d_llm = DeepSeekLLM(deepseek_api_key, deepseek_model, base_url=deepseek_base) if ("deepseek" in (args.player_x, args.player_o, args.referee)) else None
#     o_llm = OpenAILLM(openai_api_key, openai_model, base_url=openai_base) if ("openai" in (args.player_x, args.player_o, args.referee)) else None

#     # Players
#     def make_player(which: str) -> PlayerAgent:
#         if which == "gemini":
#             if not g_llm: raise RuntimeError("Gemini requested but GEMINI_API_KEY not set.")
#             return GeminiPlayer(g_llm)
#         elif which == "deepseek":
#             if not d_llm: raise RuntimeError("DeepSeek requested but DEEPSEEK_API_KEY not set.")
#             return DeepSeekPlayer(d_llm)
#         elif which == "openai":
#             if not o_llm: raise RuntimeError("OpenAI requested but OPENAI_API_KEY not set.")
#             return OpenAIPlayer(o_llm)
#         else:
#             raise RuntimeError("Unknown player backend: " + which)

#     X = make_player(args.player_x)
#     O = make_player(args.player_o)

#     # Referee
#     if args.referee == "gemini":
#         if not g_llm: raise RuntimeError("Gemini referee requested but GEMINI_API_KEY not set.")
#         R = GeminiReferee(g_llm)
#     elif args.referee == "deepseek":
#         if not d_llm: raise RuntimeError("DeepSeek referee requested but DEEPSEEK_API_KEY not set.")
#         R = DeepSeekReferee(d_llm)
#     elif args.referee == "openai":
#         if not o_llm: raise RuntimeError("OpenAI referee requested but OPENAI_API_KEY not set.")
#         R = OpenAIReferee(o_llm)
#     else:
#         raise RuntimeError("Unknown referee backend: " + args.referee)

#     # Initial state from REFEREE
#     state = R.initial_state(use_min_schema=args.min_schema, temperature=args.temperature)
#     state = sanitize_state(state)
#     if not state:
#         print("Referee did not return a valid JSON initial state.")
#         sys.exit(2)

#     print("\n=== AI vs AI — {px} vs {po} (Referee: {ref}) ===".format(px=args.player_x, po=args.player_o, ref=args.referee))
#     print(f"Models: Gemini={gemini_model} | DeepSeek={deepseek_model} | OpenAI={openai_model}")
#     print(f"Initial (turn={state.get('turn')}), next={state.get('next_player')}, status={state.get('status')}")
#     print_board(state.get("board", [EMPTY]*9))

#     for _ in range(args.max_turns):
#         if state.get("status") in ("X_wins","O_wins","draw"):
#             break

#         next_p = state.get("next_player")
#         if next_p not in ("X","O"):
#             print("Referee returned invalid next_player:", next_p)
#             break

#         # Ask the correct player for a move
#         player_agent = X if next_p == "X" else O
#         referee_substituted = False
#         try:
#             move = player_agent.choose_move(state, next_p, args.temperature)
#         except Exception as e:
#             print(f"[{next_p}] move error:", e)
#             if args.require_real_o and next_p == "O":
#                 print("Aborting: --require-real-o is set and O failed to move.")
#                 sys.exit(4)
#             move = None
#             referee_substituted = True

#         if not isinstance(move, int) or not (1 <= move <= 9):
#             move = -1  # referee self-corrects
#             referee_substituted = True

#         # Let referee apply the move (or self-correct if illegal)
#         new_state = R.apply_move(state, next_p, move, use_min_schema=args.min_schema, temperature=args.temperature)
#         new_state = sanitize_state(new_state)

#         # Validate minimal progress
#         ok, why = minimal_progress_check(state, new_state, args.min_schema)
#         if not ok:
#             correction = {
#                 "type":"progress_error",
#                 "reason": why,
#                 "requirements": {
#                     "turn": f"{state.get('turn')} -> {state.get('turn')+1}",
#                     "board_change": "exactly one index must change from ' ' to the player's mark",
#                     "last_move": "player == previous.next_player; cell matches changed index + 1",
#                     "next_player": "alternate unless status is final, then null"
#                 },
#                 "previous_state": state,
#                 "attempted_state": new_state
#             }
#             if isinstance(R, GeminiReferee):
#                 system = REFEREE_SYSTEM + "\nSchema:\n" + textwrap.dedent(MIN_SCHEMA_DESC if args.min_schema else RICH_SCHEMA_DESC).strip()
#                 user = ("Self-correct. The UPDATED state violated constraints.\n" +
#                         json.dumps(correction, ensure_ascii=False))
#                 new_state = R.llm.generate_json(system, user, gemini_state_schema(args.min_schema), temperature=args.temperature)
#             else:
#                 system = REFEREE_SYSTEM + "\n(Respond in json.)"
#                 desc = MIN_SCHEMA_DESC if args.min_schema else RICH_SCHEMA_DESC
#                 system += "\nSchema:\n" + textwrap.dedent(desc).strip()
#                 user = ("Self-correct. The UPDATED state violated constraints.\n" +
#                         json.dumps(correction, ensure_ascii=False))
#                 new_state = R.llm.generate_json(system, user, force_json=True, temperature=args.temperature)

#             new_state = sanitize_state(new_state)
#             ok2, why2 = minimal_progress_check(state, new_state, args.min_schema)
#             if not ok2:
#                 print("\n[Referee couldn’t self-correct]")
#                 print("Reason:", why2)
#                 print("Latest referee JSON:", json.dumps(new_state, indent=2, ensure_ascii=False))
#                 sys.exit(3)

#         # Show board & continue
#         lm = new_state.get("last_move") or {}
#         sub_txt = "  [referee substituted]" if referee_substituted else ""
#         print(f"Turn {new_state.get('turn')}: {lm.get('player')} -> cell {lm.get('cell')}{sub_txt}")
#         print_board(new_state.get("board", [EMPTY]*9))

#         state = new_state

#         # Pausa opcional para evitar límites del backend elegido
#         if args.sleep_between_turns > 0:
#             time.sleep(args.sleep_between_turns)

#     print("\n=== Final (per Referee LLM) ===")
#     print("Status:", state.get("status"))
#     print("Winner:", state.get("winner"))

# # ---------- CLI ----------
# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--player-x", choices=["gemini","deepseek","openai"], default="gemini",
#                     help="LLM for X")
#     ap.add_argument("--player-o", choices=["gemini","deepseek","openai"], default="deepseek",
#                     help="LLM for O")
#     ap.add_argument("--referee",  choices=["gemini","deepseek","openai"], default="gemini",
#                     help="LLM that applies moves and decides win/draw")

#     ap.add_argument("--gemini-model", default=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
#     ap.add_argument("--deepseek-model", default=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"))
#     ap.add_argument("--openai-model",  default=os.getenv("OPENAI_MODEL",  "gpt-5-mini"))

#     ap.add_argument("--max-turns", type=int, default=20)
#     ap.add_argument("--temperature", type=float, default=0.0)
#     ap.add_argument("--min-schema", action="store_true",
#                     help="Use simpler state schema (no commentary). Recommended for strictness.")
#     ap.add_argument("--sleep-between-turns", type=float, default=0.0,
#                     help="Seconds to sleep between turns to avoid rate limits (e.g., 1.5).")
#     ap.add_argument("--require-real-o", action="store_true",
#                     help="Abort if O fails to move (do not let referee substitute).")
#     args = ap.parse_args()

#     # Basic checks
#     if "gemini" in (args.player_x, args.player_o, args.referee) and not os.getenv("GEMINI_API_KEY"):
#         print("ERROR: GEMINI_API_KEY is required (export it).")
#         sys.exit(1)
#     if "deepseek" in (args.player_x, args.player_o, args.referee) and not os.getenv("DEEPSEEK_API_KEY"):
#         print("ERROR: DEEPSEEK_API_KEY is required (export it).")
#         sys.exit(1)
#     if "openai" in (args.player_x, args.player_o, args.referee) and not os.getenv("OPENAI_API_KEY"):
#         print("ERROR: OPENAI_API_KEY is required (export it).")
#         sys.exit(1)

#     run_match(args)
    
# # --- NUEVO: generador para UI en tiempo real ---
# def run_match_stream(args):
#     """
#     Igual que run_match, pero va 'yield' eventos para una UI.
#     Cada yield devuelve un dict con:
#       - event: "init" | "turn" | "final" | "error"
#       - state: estado JSON del árbitro (cuando aplica)
#       - msg: texto corto
#       - meta: info extra (modelos, quién juega, etc.)
#     """
#     try:
#         # Providers
#         gemini_api_key = os.getenv("GEMINI_API_KEY", "")
#         gemini_model   = args.gemini_model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

#         deepseek_api_key = os.getenv("DEEPSEEK_API_KEY", "")
#         deepseek_model   = args.deepseek_model or os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
#         deepseek_base    = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

#         openai_api_key   = os.getenv("OPENAI_API_KEY", "")
#         openai_model     = args.openai_model or os.getenv("OPENAI_MODEL", "gpt-5-mini")
#         openai_base      = os.getenv("OPENAI_BASE_URL", None)

#         g_llm = GeminiLLM(gemini_api_key, gemini_model) if ("gemini" in (args.player_x, args.player_o, args.referee)) else None
#         d_llm = DeepSeekLLM(deepseek_api_key, deepseek_model, base_url=deepseek_base) if ("deepseek" in (args.player_x, args.player_o, args.referee)) else None
#         o_llm = OpenAILLM(openai_api_key, openai_model, base_url=openai_base) if ("openai" in (args.player_x, args.player_o, args.referee)) else None

#         # Players
#         def make_player(which: str) -> PlayerAgent:
#             if which == "gemini":
#                 if not g_llm: raise RuntimeError("Gemini requested but GEMINI_API_KEY not set.")
#                 return GeminiPlayer(g_llm)
#             elif which == "deepseek":
#                 if not d_llm: raise RuntimeError("DeepSeek requested but DEEPSEEK_API_KEY not set.")
#                 return DeepSeekPlayer(d_llm)
#             elif which == "openai":
#                 if not o_llm: raise RuntimeError("OpenAI requested but OPENAI_API_KEY not set.")
#                 return OpenAIPlayer(o_llm)
#             else:
#                 raise RuntimeError("Unknown player backend: " + which)

#         X = make_player(args.player_x)
#         O = make_player(args.player_o)

#         # Referee
#         if args.referee == "gemini":
#             if not g_llm: raise RuntimeError("Gemini referee requested but GEMINI_API_KEY not set.")
#             R = GeminiReferee(g_llm)
#         elif args.referee == "deepseek":
#             if not d_llm: raise RuntimeError("DeepSeek referee requested but DEEPSEEK_API_KEY not set.")
#             R = DeepSeekReferee(d_llm)
#         elif args.referee == "openai":
#             if not o_llm: raise RuntimeError("OpenAI referee requested but OPENAI_API_KEY not set.")
#             R = OpenAIReferee(o_llm)
#         else:
#             raise RuntimeError("Unknown referee backend: " + args.referee)

#         # Initial state
#         state = R.initial_state(use_min_schema=args.min_schema, temperature=args.temperature)
#         state = sanitize_state(state)

#         meta = {
#             "players": {"X": args.player_x, "O": args.player_o},
#             "referee": args.referee,
#             "models": {
#                 "gemini": gemini_model,
#                 "deepseek": deepseek_model,
#                 "openai": openai_model,
#             }
#         }
#         yield {"event": "init", "state": state, "meta": meta,
#                "msg": f"Init turn={state.get('turn')} next={state.get('next_player')}"}

#         # Turns
#         for _ in range(args.max_turns):
#             if state.get("status") in ("X_wins","O_wins","draw"):
#                 break

#             next_p = state.get("next_player")
#             if next_p not in ("X","O"):
#                 yield {"event": "error", "state": state, "meta": meta,
#                        "msg": f"Invalid next_player: {next_p}"}
#                 return

#             player_agent = X if next_p == "X" else O
#             referee_substituted = False
#             try:
#                 move = player_agent.choose_move(state, next_p, args.temperature)
#             except Exception as e:
#                 move = None
#                 referee_substituted = True
#                 if args.require_real_o and next_p == "O":
#                     yield {"event": "error", "state": state, "meta": meta,
#                            "msg": f"O failed to move: {e}"}
#                     return

#             if not isinstance(move, int) or not (1 <= move <= 9):
#                 move = -1
#                 referee_substituted = True

#             new_state = R.apply_move(state, next_p, move, use_min_schema=args.min_schema, temperature=args.temperature)
#             new_state = sanitize_state(new_state)

#             ok, why = minimal_progress_check(state, new_state, args.min_schema)
#             if not ok:
#                 correction = {
#                     "type":"progress_error",
#                     "reason": why,
#                     "requirements": {
#                         "turn": f"{state.get('turn')} -> {state.get('turn')+1}",
#                         "board_change": "exactly one index must change from ' ' to the player's mark",
#                         "last_move": "player == previous.next_player; cell matches changed index + 1",
#                         "next_player": "alternate unless status is final, then null"
#                     },
#                     "previous_state": state,
#                     "attempted_state": new_state
#                 }
#                 if isinstance(R, GeminiReferee):
#                     system = REFEREE_SYSTEM + "\nSchema:\n" + textwrap.dedent(MIN_SCHEMA_DESC if args.min_schema else RICH_SCHEMA_DESC).strip()
#                     user = ("Self-correct. The UPDATED state violated constraints.\n" +
#                             json.dumps(correction, ensure_ascii=False))
#                     new_state = R.llm.generate_json(system, user, gemini_state_schema(args.min_schema), temperature=args.temperature)
#                 else:
#                     system = REFEREE_SYSTEM + "\n(Respond in json.)"
#                     desc = MIN_SCHEMA_DESC if args.min_schema else RICH_SCHEMA_DESC
#                     system += "\nSchema:\n" + textwrap.dedent(desc).strip()
#                     user = ("Self-correct. The UPDATED state violated constraints.\n" +
#                             json.dumps(correction, ensure_ascii=False))
#                     new_state = R.llm.generate_json(system, user, force_json=True, temperature=args.temperature)

#                 new_state = sanitize_state(new_state)
#                 ok2, why2 = minimal_progress_check(state, new_state, args.min_schema)
#                 if not ok2:
#                     yield {"event": "error", "state": new_state, "meta": meta,
#                            "msg": f"Referee couldn’t self-correct: {why2}"}
#                     return

#             lm = new_state.get("last_move") or {}
#             sub_txt = " (referee substituted)" if referee_substituted else ""
#             yield {"event": "turn", "state": new_state, "meta": meta,
#                    "msg": f"Turn {new_state.get('turn')}: {lm.get('player')} -> {lm.get('cell')}{sub_txt}"}

#             state = new_state
#             if args.sleep_between_turns > 0:
#                 time.sleep(args.sleep_between_turns)

#         # Final
#         yield {"event": "final", "state": state, "meta": meta,
#                "msg": f"Final: {state.get('status')} (winner={state.get('winner')})"}

#     except Exception as e:
#         yield {"event": "error", "state": None, "meta": {}, "msg": f"{type(e).__name__}: {e}"}


# if __name__ == "__main__":
#     main()
