#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI vs AI Tic-Tac-Toe (Gemini, DeepSeek, ChatGPT/OpenAI)
- Dos AIs juegan (X y O).
- Un tercer LLM hace de árbitro (aplica jugadas, mantiene estado, decide ganador).
- Strict JSON + validaciones (turn++ y solo una celda cambia).
- Retries/backoff básicos para 429/503 en Gemini.
- LOGS detallados (prompts usados, respuestas crudas truncadas, diffs de tablero, self-corrections).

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

import os, json, sys, argparse, textwrap, re, time, logging
from typing import Dict, Any, List, Optional, Tuple

# ==== Providers ====
from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError
from openai import OpenAI as OpenAIClient  # sirve para DeepSeek (base_url) y para OpenAI oficial

# ---------- Utilities ----------
EMPTY = " "  # representación estandarizada de celda vacía
LOG = logging.getLogger("ai-tictactoe")

# --- logging helpers ---
def setup_logging(level: str = "INFO", no_color: bool = False):
    lvl = getattr(logging, level.upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    fmt_plain = "%(asctime)s | %(levelname)s | %(message)s"
    if no_color:
        formatter = logging.Formatter(fmt_plain, datefmt="%H:%M:%S")
    else:
        # colores simples ANSI
        COL = {
            "DEBUG": "\033[36m",  # cyan
            "INFO": "\033[32m",   # green
            "WARNING": "\033[33m",# yellow
            "ERROR": "\033[31m",  # red
            "RESET": "\033[0m",
        }
        class ColorFmt(logging.Formatter):
            def format(self, record):
                level = record.levelname
                color = COL.get(level, "")
                reset = COL["RESET"]
                base = super().format(record)
                return f"{color}{base}{reset}"
        formatter = ColorFmt(fmt_plain, datefmt="%H:%M:%S")
    handler.setFormatter(formatter)
    LOG.setLevel(lvl)
    LOG.handlers = [handler]

def _trunc(s: Optional[str], n: int) -> str:
    if s is None:
        return ""
    return s if len(s) <= n else s[:n] + " …[truncated]"

def _safe_dict_preview(d: Any, n: int) -> str:
    try:
        return _trunc(json.dumps(d, ensure_ascii=False), n)
    except Exception:
        return _trunc(str(d), n)

def trunc_len_env() -> int:
    try:
        return int(os.getenv("TRUNC", "400"))
    except Exception:
        return 400

# --- NEW: helpers for robust move extraction & debug logging ---
ALIAS_KEYS = ("move", "cell", "index", "position", "slot")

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

# --- NEW: local game-logic checks ---
WIN_LINES = [(0,1,2),(3,4,5),(6,7,8), (0,3,6),(1,4,7),(2,5,8), (0,4,8),(2,4,6)]

def local_winner(board: List[str]) -> Optional[str]:
    for a,b,c in WIN_LINES:
        if board[a] != " " and board[a] == board[b] == board[c]:
            return board[a]
    return None

def board_full(board: List[str]) -> bool:
    return all(cell in ("X","O") for cell in board)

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

# --- NEW: higher-level game logic validation (wins/draw consistency) ---
def game_logic_check(curr: Dict[str, Any]) -> Tuple[bool, str]:
    b = curr.get("board", [" "]*9)
    status = curr.get("status")
    winner = curr.get("winner")
    lw = local_winner(b)

    if lw is not None:
        # Debe declarar correctamente el ganador
        exp_status = f"{lw}_wins"
        if status != exp_status or winner != lw:
            return False, f"inconsistent win: local_winner={lw} but status={status}, winner={winner}"
        # En estado final no debe haber next_player (lo revisa minimal_progress_check)
        return True, "ok-win"

    # No hay ganador local
    if status in ("X_wins","O_wins"):
        return False, f"status declares {status} but local_winner is None"

    if status == "draw":
        if winner is not None:
            return False, "draw must have winner=null"
        if not board_full(b):
            return False, "draw requires a full board with no winner"
        return True, "ok-draw"

    # ongoing
    if status == "ongoing":
        if board_full(b):
            return False, "board is full but status is ongoing"
        return True, "ok-ongoing"

    return False, f"unknown status: {status}"

# --- NEW: Robust move parsing from dict/raw ---
MOVE_RE = re.compile(
    r'(?is)\b(?:move|cell|index|position|slot)\b\s*[:=]\s*(?:\{[^}]*?\b(value|cell|index)\b\s*[:=]\s*)?([1-9])'
)

def robust_move_from_obj_or_raw(obj, raw):
    # dict -> tolerante a mayúsculas y a objetos anidados
    if isinstance(obj, dict):
        lower = {str(k).lower(): v for k,v in obj.items()}
        for k in ("move","cell","index","position","slot"):
            v = lower.get(k)
            if isinstance(v, dict):
                for kk in ("value","cell","index","slot","move"):
                    vv = v.get(kk)
                    if isinstance(vv, int) and 1 <= vv <= 9: return vv
                    if isinstance(vv, str) and vv.isdigit():
                        x = int(vv);  return x if 1 <= x <= 9 else None
            if isinstance(v, int) and 1 <= v <= 9: return v
            if isinstance(v, str) and v.isdigit():
                x = int(v);  return x if 1 <= x <= 9 else None
    # texto bruto
    if raw:
        m = MOVE_RE.search(raw)
        if m: return int(m.group(2))
        m2 = re.search(r'\b([1-9])\b', raw)
        if m2: return int(m2.group(1))
    return None

# === DEBUG PRINTS MUY SIMPLES ===
PRINT_IO = os.getenv("PRINT_IO", "0") == "1"  # export PRINT_IO=1 para activar

def dprint(label: str, val=None, n: int = 800):
    if not PRINT_IO:
        return
    try:
        if isinstance(val, str):
            s = val
        else:
            s = json.dumps(val, ensure_ascii=False)
    except Exception:
        s = str(val)
    print(f"[DBG] {label}: " + (s if len(s) <= n else s[:n] + " …[truncated]"))

def oneline(s: Optional[str]) -> str:
    return (s or "").replace("\r", " ").replace("\n", " ")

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

# --- Player prompt templates (Simple vs Perfect) ---
SIMPLE_PLAYER_SYSTEM_TMPL = """ROLE: PLAYER '{mark}' in Tic-Tac-Toe.
OBJECTIVE: return ONLY the move, never the full game state.

OUTPUT (mandatory):
- Exactly one line of valid JSON in the form: {{"move": N}}
- Where N ∈ {{1,2,3,4,5,6,7,8,9}}
- Forbidden: extra text, explanations, additional keys, arrays, nested objects, code blocks, board, "last_move", "status", etc.

LEGALITY CRITERIA:
- "Empty" = the cell contains exactly " " (a single space).
- You must ALWAYS choose an empty cell.

EXAMPLES (valid):
{{"move": 5}}
{{"move": 1}}

EXAMPLES (invalid, DO NOT do this):
{{"cell": 5}}
{{"move": "5"}}
{{"move": 10}}
{{"turn":1,"board":[...]}}   <-- this is the referee’s job, DO NOT return it.
"""

# Deterministic perfect play policy (minimax with deterministic rules)
PERFECT_PLAYER_SYSTEM_TMPL = SIMPLE_PLAYER_SYSTEM_TMPL + """
PERFECT POLICY (deterministic):
1) If you can win now, do it.
2) If the opponent can win on their next turn, block them.
3) Prefer creating a "fork"; otherwise, block opponent forks.
4) If there is a tie in value, prefer center (5), then corners (1,3,7,9), then edges (2,4,6,8).
5) If still tied, choose the lowest index.
"""

PLAYER_USER_SIMPLE_TMPL = """PREVIOUS_STATE:
{prev}

Respond ONLY with: {{"move": N}}"""

PLAYER_USER_PERFECT_TMPL = """PREVIOUS_STATE:
{prev}

Apply the PERFECT POLICY indicated in your system instructions.
Respond ONLY with: {{"move": N}}"""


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

# --- helper to build player prompts per mode/backend ---
def build_player_prompts(mark: str, prev_state: Dict[str, Any], prompt_mode: str, backend: str) -> Tuple[str, str]:
    if prompt_mode == "perfect":
        system = PERFECT_PLAYER_SYSTEM_TMPL.format(mark=mark)
        user   = PLAYER_USER_PERFECT_TMPL.format(mark=mark, prev=json.dumps(prev_state, ensure_ascii=False))
    else:
        system = SIMPLE_PLAYER_SYSTEM_TMPL.format(mark=mark)
        user   = PLAYER_USER_SIMPLE_TMPL.format(mark=mark, prev=json.dumps(prev_state, ensure_ascii=False))

    # Para no-Gemini
    if backend in ("deepseek","openai"):
        system = system.replace("STRICT JSON", "STRICT JSON (json)")
        # 👇 Añade el token 'json' al prompt del usuario para cumplir la validación de DeepSeek
        user += "\nResponde en JSON puro: {\"move\": N}. (json)"

    # Para Gemini
    if backend == "gemini":
        user += "\nRespond ONLY application/json matching {\"move\": <int 1..9>} with no extra keys."

    return system, user

# ---------- Provider wrappers ----------
class GeminiLLM:
    def __init__(self, api_key: str, model: str):
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is required for Gemini provider.")
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.last_raw: Optional[str] = None  # NEW: store last raw text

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
                # always print minimal IO when PRINT_IO=1
                #dprint("GEMINI system", system)
                #dprint("GEMINI user", user)

                if LOG.isEnabledFor(logging.DEBUG):
                    tlen = trunc_len_env()
                    LOG.debug("[Gemini->generate_content] model=%s temp=%.2f", self.model, temperature)
                    LOG.debug("  system: %s", _trunc(system, tlen))
                    LOG.debug("  user  : %s", _trunc(user, tlen))
                    LOG.debug("  schema: %s", "yes" if schema else "no")

                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=user,
                    config=cfg,
                )
                self.last_raw = resp.text  # NEW: capture raw
                dprint("GEMINI raw", oneline(self.last_raw))
                if LOG.isEnabledFor(logging.DEBUG):
                    LOG.debug("[Gemini<-response] %s", _trunc(self.last_raw, trunc_len_env()))
                obj = json.loads(resp.text)
                dprint("GEMINI parsed obj", obj)
                return obj

            except ClientError as e:
                if getattr(e, "status_code", None) == 429:
                    delay = self._parse_retry_delay(getattr(e, "response_json", {}) or {})
                    LOG.warning("[Gemini 429] quota/rate limit. Retrying in %ss (attempt %s/%s)...", delay, attempt, max_attempts)
                    time.sleep(delay + 1)
                    continue
                raise

            except ServerError as e:
                if getattr(e, "status_code", None) == 503:
                    delay = min(15, 3 * attempt)
                    LOG.warning("[Gemini 503] overloaded. Retrying in %ss (attempt %s/%s)...", delay, attempt, max_attempts)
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
        self.last_raw: Optional[str] = None  # NEW: store last raw text

    def generate_json(self, system: str, user: str, force_json: bool = True, temperature: float = 0.0) -> Dict[str, Any]:
        kwargs = {
            "model": self.model,
            "messages": [{"role":"system","content": system}, {"role":"user","content": user}],
        }
        if temperature is not None:
            kwargs["temperature"] = float(temperature)
        if force_json:
            kwargs["response_format"] = {"type": "json_object"}

        # always print minimal IO when PRINT_IO=1
        #dprint("DEEPSEEK system", system)
        #dprint("DEEPSEEK user", user)

        if LOG.isEnabledFor(logging.DEBUG):
            tlen = trunc_len_env()
            LOG.debug("[DeepSeek->chat] model=%s temp=%s json=%s", self.model, temperature, force_json)
            LOG.debug("  system: %s", _trunc(system, tlen))
            LOG.debug("  user  : %s", _trunc(user, tlen))

        resp = self.client.chat.completions.create(**kwargs)
        content = resp.choices[0].message.content
        self.last_raw = content  # NEW
        dprint("DEEPSEEK raw", oneline(self.last_raw))
        if LOG.isEnabledFor(logging.DEBUG):
            LOG.debug("[DeepSeek<-response] %s", _trunc(content, trunc_len_env()))
        obj = extract_json(content)
        dprint("DEEPSEEK parsed obj", obj)
        if obj is None:
            m = re.search(r"\b([1-9])\b", content or "")
            if m:
                return {"move": int(m.group(1))}
            raise RuntimeError(f"DeepSeek returned non-JSON and couldn’t recover. RAW:\n{content}")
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
        self.last_raw: Optional[str] = None  # NEW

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

        # always print minimal IO when PRINT_IO=1
        #dprint("OPENAI system", system)
        #dprint("OPENAI user", user)

        try:
            if LOG.isEnabledFor(logging.DEBUG):
                tlen = trunc_len_env()
                LOG.debug("[OpenAI->chat] model=%s temp=%s json=%s", self.model, temperature, force_json)
                LOG.debug("  system: %s", _trunc(system, tlen))
                LOG.debug("  user  : %s", _trunc(user, tlen))
            resp = self.client.chat.completions.create(**kwargs)
        except Exception as e:
            msg = str(e)
            if "temperature" in msg and "Unsupported value" in msg and tried_with_temp:
                kwargs.pop("temperature", None)
                resp = self.client.chat.completions.create(**kwargs)
            else:
                raise

        content = resp.choices[0].message.content
        self.last_raw = content  # NEW
        dprint("OPENAI raw", oneline(self.last_raw))
        if LOG.isEnabledFor(logging.DEBUG):
            LOG.debug("[OpenAI<-response] %s", _trunc(content, trunc_len_env()))
        obj = extract_json(content)
        dprint("OPENAI parsed obj", obj)
        if obj is None:
            m = re.search(r"\b([1-9])\b", content or "")
            if m:
                return {"move": int(m.group(1))}
            raise RuntimeError(f"OpenAI returned non-JSON and couldn’t recover. RAW:\n{content}")
        return obj

# ---------- Agents ----------
class PlayerAgent:
    def __init__(self, prompt_mode: str):
        self.prompt_mode = prompt_mode  # "simple" | "perfect"
    def choose_move(self, prev_state: Dict[str, Any], mark: str, temperature: float) -> int:
        raise NotImplementedError

class GeminiPlayer(PlayerAgent):
    def __init__(self, llm: GeminiLLM, prompt_mode: str):
        super().__init__(prompt_mode); self.llm = llm
    def choose_move(self, prev_state, mark, temperature):
        system, user = build_player_prompts(mark, prev_state, self.prompt_mode, backend="gemini")
        dprint(f"PLAYER {mark} prev_state", prev_state)
        dprint(f"PLAYER {mark} prompt (user)", user)

        obj = self.llm.generate_json(system, user, schema=None, temperature=temperature)

        dprint(f"PLAYER {mark} obj", obj)
        dprint(f"PLAYER {mark} raw", oneline(getattr(self.llm, 'last_raw', '')))

        mv = robust_move_from_obj_or_raw(obj, getattr(self.llm, 'last_raw', None))
        dprint(f"PLAYER {mark} parsed move", mv)

        if mv is None:
            empties = [i+1 for i,v in enumerate(prev_state["board"]) if v == " "]
            if empties: return empties[0]
            raise RuntimeError("Invalid move and no empty cells.")
        return mv

class DeepSeekPlayer(PlayerAgent):
    def __init__(self, llm: DeepSeekLLM, prompt_mode: str):
        super().__init__(prompt_mode)
        self.llm = llm
    def choose_move(self, prev_state, mark, temperature):
        system, user = build_player_prompts(mark, prev_state, self.prompt_mode, backend="deepseek")
        dprint(f"PLAYER {mark} prev_state", prev_state)
        dprint(f"PLAYER {mark} prompt (user)", user)

        obj = self.llm.generate_json(system, user, force_json=True, temperature=temperature)

        dprint(f"PLAYER {mark} obj", obj)
        dprint(f"PLAYER {mark} raw", oneline(getattr(self.llm, 'last_raw', '')))

        mv = robust_move_from_obj_or_raw(obj, getattr(self.llm, 'last_raw', None))
        dprint(f"PLAYER {mark} parsed move", mv)

        if mv is None:
            raw = getattr(self.llm, 'last_raw', None)
            raise RuntimeError(f"Invalid payload. OBJ={obj} RAW~={oneline(raw)}")
        return mv

class OpenAIPlayer(PlayerAgent):
    def __init__(self, llm: OpenAILLM, prompt_mode: str):
        super().__init__(prompt_mode)
        self.llm = llm
    def choose_move(self, prev_state, mark, temperature):
        system, user = build_player_prompts(mark, prev_state, self.prompt_mode, backend="openai")
        dprint(f"PLAYER {mark} prev_state", prev_state)
        dprint(f"PLAYER {mark} prompt (user)", user)

        obj = self.llm.generate_json(system, user, force_json=True, temperature=temperature)

        dprint(f"PLAYER {mark} obj", obj)
        dprint(f"PLAYER {mark} raw", oneline(getattr(self.llm, 'last_raw', '')))

        mv = robust_move_from_obj_or_raw(obj, getattr(self.llm, 'last_raw', None))
        dprint(f"PLAYER {mark} parsed move", mv)

        if mv is None:
            raw = getattr(self.llm, 'last_raw', None)
            raise RuntimeError(f"Invalid payload. OBJ={obj} RAW~={oneline(raw)}")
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
        dprint("REF(gemini) init obj", obj)
        return obj
    def apply_move(self, prev_state, player, cell, use_min_schema, temperature):
        dprint("REF(gemini) apply PREV", prev_state)
        dprint("REF(gemini) apply PROPOSED", {"player": player, "cell": int(cell)})
        schema = gemini_state_schema(use_min_schema)
        user = REFEREE_APPLY_USER.format(prev=json.dumps(prev_state, ensure_ascii=False), player=player, cell=int(cell))
        obj = self.llm.generate_json(REFEREE_SYSTEM, user, schema, temperature=temperature)
        dprint("REF(gemini) apply NEW", obj)
        return obj

class DeepSeekReferee(RefereeAgent):
    def __init__(self, llm: DeepSeekLLM):
        self.llm = llm
    def initial_state(self, use_min_schema, temperature):
        desc = MIN_SCHEMA_DESC if use_min_schema else RICH_SCHEMA_DESC
        system = REFEREE_SYSTEM + "\nSchema:\n" + textwrap.dedent(desc).strip() + "\n(Respond in json.)"
        obj = self.llm.generate_json(system, REFEREE_INIT_USER, force_json=True, temperature=temperature)
        dprint("REF(deepseek) init obj", obj)
        return obj
    def apply_move(self, prev_state, player, cell, use_min_schema, temperature):
        dprint("REF(deepseek) apply PREV", prev_state)
        dprint("REF(deepseek) apply PROPOSED", {"player": player, "cell": int(cell)})
        desc = MIN_SCHEMA_DESC if use_min_schema else RICH_SCHEMA_DESC
        system = REFEREE_SYSTEM + "\nSchema:\n" + textwrap.dedent(desc).strip() + "\n(Respond in json.)"
        user = REFEREE_APPLY_USER.format(prev=json.dumps(prev_state, ensure_ascii=False), player=player, cell=int(cell))
        obj = self.llm.generate_json(system, user, force_json=True, temperature=temperature)
        dprint("REF(deepseek) apply NEW", obj)
        return obj

class OpenAIReferee(RefereeAgent):
    def __init__(self, llm: OpenAILLM):
        self.llm = llm
    def initial_state(self, use_min_schema, temperature):
        desc = MIN_SCHEMA_DESC if use_min_schema else RICH_SCHEMA_DESC
        system = REFEREE_SYSTEM + "\nSchema:\n" + textwrap.dedent(desc).strip() + "\n(Respond in json.)"
        obj = self.llm.generate_json(system, REFEREE_INIT_USER, force_json=True, temperature=temperature)
        dprint("REF(openai) init obj", obj)
        return obj
    def apply_move(self, prev_state, player, cell, use_min_schema, temperature):
        dprint("REF(openai) apply PREV", prev_state)
        dprint("REF(openai) apply PROPOSED", {"player": player, "cell": int(cell)})
        desc = MIN_SCHEMA_DESC if use_min_schema else RICH_SCHEMA_DESC
        system = REFEREE_SYSTEM + "\nSchema:\n" + textwrap.dedent(desc).strip() + "\n(Respond in json.)"
        user = REFEREE_APPLY_USER.format(prev=json.dumps(prev_state, ensure_ascii=False), player=player, cell=int(cell))
        obj = self.llm.generate_json(system, user, force_json=True, temperature=temperature)
        dprint("REF(openai) apply NEW", obj)
        return obj

# ---------- Game orchestration ----------

def _self_correct_with(Ref, args, state, new_state, reason: str, extra_requirements: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    correction = {
        "type":"progress_error",
        "reason": reason,
        "requirements": {
            "turn": f"{state.get('turn')} -> {state.get('turn')+1}",
            "board_change": "exactly one index must change from ' ' to the player's mark",
            "last_move": "player == previous.next_player; cell matches changed index + 1",
            "next_player": "alternate unless status is final, then null"
        },
        "previous_state": state,
        "attempted_state": new_state
    }
    if extra_requirements:
        correction["requirements"].update(extra_requirements)

    if isinstance(Ref, GeminiReferee):
        system = REFEREE_SYSTEM + "\nSchema:\n" + textwrap.dedent(MIN_SCHEMA_DESC if args.min_schema else RICH_SCHEMA_DESC).strip()
        user = ("Self-correct. The UPDATED state violated constraints.\n" +
                json.dumps(correction, ensure_ascii=False))
        new_state = Ref.llm.generate_json(system, user, gemini_state_schema(args.min_schema), temperature=args.temperature)
    else:
        system = REFEREE_SYSTEM + "\n(Respond in json.)"
        desc = MIN_SCHEMA_DESC if args.min_schema else RICH_SCHEMA_DESC
        system += "\nSchema:\n" + textwrap.dedent(desc).strip()
        user = ("Self-correct. The UPDATED state violated constraints.\n" +
                json.dumps(correction, ensure_ascii=False))
        # llama al LLM correspondiente (DeepSeek/OpenAI) a través del wrapper de ese árbitro
        new_state = Ref.llm.generate_json(system, user, force_json=True, temperature=args.temperature)
    return sanitize_state(new_state)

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
    def make_player(which: str, prompt_mode: str):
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

    LOG.info("=== AI vs AI — %s vs %s (Referee: %s) ===", args.player_x, args.player_o, args.referee)
    LOG.info("Models: Gemini=%s | DeepSeek=%s | OpenAI=%s", gemini_model, deepseek_model, openai_model)
    LOG.info("Prompt mode (players): %s", args.prompt_mode)
    LOG.info("Initial (turn=%s), next=%s, status=%s", state.get('turn'), state.get('next_player'), state.get('status'))
    print_board(state.get("board", [EMPTY]*9))

    for _ in range(args.max_turns):
        if state.get("status") in ("X_wins","O_wins","draw"):
            break

        next_p = state.get("next_player")
        if next_p not in ("X","O"):
            LOG.error("Referee returned invalid next_player: %s", next_p)
            break

        # Ask the correct player for a move
        player_agent = X if next_p == "X" else O
        referee_substituted = False
        try:
            move = player_agent.choose_move(state, next_p, args.temperature)
        except Exception as e:
            LOG.error("[%s] move error: %s", next_p, e)
            raw = None
            if hasattr(player_agent, 'llm') and hasattr(player_agent.llm, 'last_raw'):
                raw = player_agent.llm.last_raw
            if raw:
                prev = _trunc((raw or "").strip().replace("\n"," "), args.truncate)
                LOG.error("[%s] RAW~: %s", next_p, prev)
            if args.require_real_o and next_p == "O":
                LOG.error("Aborting: --require-real-o is set and O failed to move.")
                sys.exit(4)
            move = None
            referee_substituted = True

        if not isinstance(move, int) or not (1 <= move <= 9):
            move = -1  # referee self-corrects
            referee_substituted = True

        # Let referee apply the move (or self-correct if illegal)
        LOG.debug("[Referee<-apply_move] player=%s proposed_cell=%s", next_p, move)
        new_state = R.apply_move(state, next_p, move, use_min_schema=args.min_schema, temperature=args.temperature)
        new_state = sanitize_state(new_state)

        # Validate minimal progress
        ok, why = minimal_progress_check(state, new_state, args.min_schema)
        if not ok:
            LOG.warning("[Referee] minimal_progress_check failed: %s — attempting self-correct", why)
            new_state = _self_correct_with(R, args, state, new_state, why)
            ok2, why2 = minimal_progress_check(state, new_state, args.min_schema)
            if not ok2:
                LOG.error("[Referee couldn’t self-correct] %s", why2)
                LOG.error("Latest referee JSON: %s", _safe_dict_preview(new_state, args.truncate))
                sys.exit(3)

        # Validate high-level game logic (wins/draw consistency)
        okGL, whyGL = game_logic_check(new_state)
        if not okGL:
            LOG.warning("[Referee] game_logic_check failed: %s — attempting self-correct", whyGL)
            new_state = _self_correct_with(R, args, state, new_state, whyGL, extra_requirements={
                "game_logic": "status must match local 3-in-a-row winner; draw requires full board with no winner"
            })
            okGL2, whyGL2 = game_logic_check(new_state)
            if not okGL2:
                LOG.error("[Referee couldn’t self-correct game-logic] %s", whyGL2)
                LOG.error("Latest referee JSON: %s", _safe_dict_preview(new_state, args.truncate))
                sys.exit(3)

        # Show board & continue
        lm = new_state.get("last_move") or {}
        sub_txt = "  [referee substituted]" if referee_substituted else ""
        # diff breve
        diffs = diff_indices(state["board"], new_state["board"])
        if diffs:
            i = diffs[0]
            LOG.info("Turn %s: %s -> cell %s%s | diff: idx=%s %s→%s | status: %s→%s",
                     new_state.get('turn'), lm.get('player'), lm.get('cell'), sub_txt,
                     i+1, state['board'][i], new_state['board'][i],
                     state.get('status'), new_state.get('status'))
        else:
            LOG.info("Turn %s: %s -> cell %s%s", new_state.get('turn'), lm.get('player'), lm.get('cell'), sub_txt)
        print_board(new_state.get("board", [EMPTY]*9))

        state = new_state

        # Pausa opcional para evitar límites del backend elegido
        if args.sleep_between_turns > 0:
            time.sleep(args.sleep_between_turns)

    LOG.info("=== Final (per Referee LLM) ===")
    LOG.info("Status: %s", state.get("status"))
    LOG.info("Winner: %s", state.get("winner"))

# --- Stream generator (UI) ---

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
        def make_player(which: str, prompt_mode: str):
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
                new_state = _self_correct_with(R, args, state, new_state, why)
                ok2, why2 = minimal_progress_check(state, new_state, args.min_schema)
                if not ok2:
                    yield {"event": "error", "state": new_state, "meta": meta,
                           "msg": f"Referee couldn’t self-correct: {why2}"}
                    return

            okGL, whyGL = game_logic_check(new_state)
            if not okGL:
                new_state = _self_correct_with(R, args, state, new_state, whyGL, extra_requirements={
                    "game_logic": "status must match local 3-in-a-row winner; draw requires full board with no winner"
                })
                okGL2, whyGL2 = game_logic_check(new_state)
                if not okGL2:
                    yield {"event": "error", "state": new_state, "meta": meta,
                           "msg": f"Referee couldn’t self-correct game-logic: {whyGL2}"}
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

    # Prompt mode for players
    ap.add_argument("--prompt-mode", choices=["simple","perfect"], default="simple",
                    help="Choose player prompt strategy: 'simple' or 'perfect' (minimax).")

    # Logging flags
    ap.add_argument("--log-level", default="INFO", help="Logging level: DEBUG, INFO, WARNING, ERROR")
    ap.add_argument("--debug-io", action="store_true", help="Log full system/user prompts and raw responses")
    ap.add_argument("--truncate", type=int, default=400, help="Max chars for logged payloads when not using --debug-io")
    ap.add_argument("--no-color", action="store_true", help="Disable ANSI colors in logs")

    args = ap.parse_args()

    # Configure logging
    setup_logging(args.log_level, args.no_color)
    # Bind truncation env (usado por helpers)
    if not args.debug_io:
        os.environ["TRUNC"] = str(args.truncate)
    else:
        os.environ["TRUNC"] = str(10**9)  # sin truncamiento práctico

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

if __name__ == "__main__":
    main()
