#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from typing import List, Optional
from flask import Flask, request, jsonify
from flask_cors import CORS
import requests
import json
import random
import logging
from contextvars import ContextVar
import traceback

API_URL = "http://localhost:11434/api/chat"

app = Flask(__name__)
CORS(app)  # Permite abrir index.html desde file:// o cualquier origen

# -----------------------
# Configuración de logging
# -----------------------
logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(levelname)s %(message)s")

# Buffer de logs por request (seguro en concurrencia simple con contextvars)
_ctx_logs: ContextVar = ContextVar("ctx_logs", default=None)

def _start_logs():
    _ctx_logs.set([])

def _append_log(msg: str, obj=None):
    """Agrega un mensaje al buffer por request y también a app.logger.debug."""
    try:
        if obj is not None:
            try:
                pretty = json.dumps(obj, ensure_ascii=False, indent=2)
            except Exception:
                pretty = str(obj)
            entry = f"{msg}:\n{pretty}"
        else:
            entry = msg
        logs = _ctx_logs.get()
        if logs is not None:
            logs.append(entry)
        app.logger.debug(entry)
    except Exception:
        app.logger.debug(f"[LOG ERROR] {msg} (no se pudo formatear objeto)")

def _get_logs():
    return _ctx_logs.get() or []

# =======================
# Utilidades de Tic-Tac-Toe
# =======================
def winner(board: List[str]) -> Optional[str]:
    wins = [
        (0,1,2),(3,4,5),(6,7,8),
        (0,3,6),(1,4,7),(2,5,8),
        (0,4,8),(2,4,6)
    ]
    for a,b,c in wins:
        if board[a] != " " and board[a] == board[b] == board[c]:
            return board[a]
    if all(cell != " " for cell in board):
        return "draw"
    return None

def valid_moves(board: List[str]) -> List[int]:
    return [i + 1 for i,v in enumerate(board) if v == " "]

def render_board(board: List[str]) -> str:
    lines = []
    for r in range(3):
        row = []
        for c in range(3):
            i = r*3 + c
            row.append(board[i] if board[i] != " " else str(i+1))
        lines.append(" | ".join(row))
        if r < 2:
            lines.append("-"*9)
    return "\n".join(lines)

# =======================
# Minimax (modo Imposible)
# =======================
def other(mark: str) -> str:
    return "O" if mark == "X" else "X"

def eval_terminal(board: List[str], ai_mark: str, human_mark: str, depth: int) -> Optional[int]:
    """
    Retorna la evaluación si es estado terminal:
    +10 - depth si gana la IA, -10 + depth si gana humano, 0 si empate.
    """
    w = winner(board)
    if w == ai_mark:
        return 10 - depth
    if w == human_mark:
        return -10 + depth
    if w == "draw":
        return 0
    return None  # no terminal

def minimax(board: List[str], current: str, ai_mark: str, human_mark: str,
            alpha: int, beta: int, depth: int) -> int:
    term = eval_terminal(board, ai_mark, human_mark, depth)
    if term is not None:
        return term

    moves = valid_moves(board)
    if current == ai_mark:
        best = -999
        for mv in moves:
            board[mv-1] = current
            score = minimax(board, other(current), ai_mark, human_mark, alpha, beta, depth + 1)
            board[mv-1] = " "
            if score > best:
                best = score
            if score > alpha:
                alpha = score
            if beta <= alpha:
                break
        return best
    else:
        best = 999
        for mv in moves:
            board[mv-1] = current
            score = minimax(board, other(current), ai_mark, human_mark, alpha, beta, depth + 1)
            board[mv-1] = " "
            if score < best:
                best = score
            if score < beta:
                beta = score
            if beta <= alpha:
                break
        return best

def minimax_best_move(board: List[str], ai_mark: str, human_mark: str) -> int:
    """
    Elige la jugada con mejor score. Si hay empate, elige la casilla numéricamente más baja
    (determinismo).
    """
    best_score = -999
    best_moves: List[int] = []
    for mv in valid_moves(board):
        board[mv-1] = ai_mark
        score = minimax(board, human_mark, ai_mark, human_mark, -1000, 1000, 0)
        board[mv-1] = " "
        if score > best_score:
            best_score = score
            best_moves = [mv]
        elif score == best_score:
            best_moves.append(mv)
    return min(best_moves) if best_moves else random.choice(valid_moves(board))

# =======================
# LLM
# =======================
def call_llm(model: str, board: List[str], ai_mark: str, human_mark: str,
             mode: str = "hard") -> Optional[int]:
    """
    Llama SIEMPRE al LLM. No hace pre-chequeos de decisión en Python.
    Solo calcula información derivada para mostrársela al modelo en el prompt.
    """
    board_text = render_board(board)
    legal = valid_moves(board)
    if not legal:
        _append_log("[LLM] No hay movimientos legales; no se llama al LLM.")
        return None

    # ---- Derivados ESTRUCTURADOS que verá el LLM (no decisión) ----
    wins = [
        (0,1,2),(3,4,5),(6,7,8),
        (0,3,6),(1,4,7),(2,5,8),
        (0,4,8),(2,4,6)
    ]

    def immediate_wins_for(mark: str) -> List[int]:
        moves = []
        for (a,b,c) in wins:
            line = [board[a], board[b], board[c]]
            idxs = [a,b,c]
            if line.count(mark) == 2 and line.count(" ") == 1:
                empty_idx = idxs[line.index(" ")]
                # 1..9
                mv = empty_idx + 1
                if mv in legal:
                    moves.append(mv)
        return sorted(set(moves))

    ai_immediate = immediate_wins_for(ai_mark)
    human_immediate = immediate_wins_for(human_mark)

    corners = [1,3,7,9]
    sides   = [2,4,6,8]
    free_corners = [m for m in corners if m in legal]
    free_sides   = [m for m in sides   if m in legal]
    center_free  = 5 in legal

    # ---- System prompt por modo (sin decisiones locales) ----
    mode = (mode or "hard").lower()
    if mode == "hard":
        system_prompt = (
            "Eres un motor de Gato (Tic-Tac-Toe) muy fuerte (casi perfecto).\n"
            f"Juegas como '{ai_mark}', el humano es '{human_mark}'.\n"
            "Debes cumplir este CONTRATO DE DECISIÓN, en este orden:\n"
            "  1) Si 'ai_immediate_wins' NO está vacío, DEVUELVE el MENOR número de esa lista.\n"
            "  2) EN OTRO CASO, si 'human_immediate_wins' NO está vacío, DEVUELVE el MENOR número de esa lista.\n"
            "  3) EN OTRO CASO, prioriza: centro (5) > esquinas libres > lados libres.\n"
            "  4) Si varias opciones empatan, elige la casilla con el número más bajo.\n"
            "Responde SOLO un JSON válido de la forma: {\"move\": <entero>}."
        )
        temperature = 0.0
        top_k = 1
    elif mode == "moderate":
        system_prompt = (
            "Eres un buen jugador de Gato (Tic-Tac-Toe).\n"
            f"Juegas como '{ai_mark}', el humano es '{human_mark}'.\n"
            "Sigue el contrato de decisión, pero puedes fallar ocasionalmente entre opciones equivalentes.\n"
            "Responde SOLO JSON: {\"move\": <entero>}."
        )
        temperature = 0.35
        top_k = 20
    elif mode == "easy":
        system_prompt = (
            "Eres un jugador casual de Gato (Tic-Tac-Toe) y puedes cometer errores.\n"
            f"Juegas como '{ai_mark}', el humano es '{human_mark}'.\n"
            "Responde SOLO JSON: {\"move\": <entero>}."
        )
        temperature = 0.65
        top_k = 40
    else:
        system_prompt = (
            "Eres un motor de Gato (Tic-Tac-Toe) fuerte.\n"
            f"Juegas como '{ai_mark}', el humano es '{human_mark}'.\n"
            "Responde SOLO JSON: {\"move\": <entero>}."
        )
        temperature = 0.1
        top_k = 5

    # ---- User prompt con CONTEXTO ESTRUCTURADO ----
    user_prompt = (
        "Estado del tablero (números = casillas libres):\n"
        f"{board_text}\n\n"
        "Contexto estructurado:\n"
        f"- board_array: {board}\n"
        f"- ai_mark: {ai_mark}\n"
        f"- human_mark: {human_mark}\n"
        f"- valid_moves: {legal}\n"
        f"- lines (1..9): {( (1,2,3),(4,5,6),(7,8,9),(1,4,7),(2,5,8),(3,6,9),(1,5,9),(3,5,7) )}\n"
        f"- ai_immediate_wins: {ai_immediate}\n"
        f"- human_immediate_wins: {human_immediate}\n"
        f"- center_free: {center_free}\n"
        f"- free_corners: {free_corners}\n"
        f"- free_sides: {free_sides}\n\n"
        "Debes cumplir el CONTRATO DE DECISIÓN indicado en el System prompt.\n"
        "Devuelve únicamente un JSON que cumpla el esquema: {\"move\": <entero>}.\n"
        "El valor de \"move\" DEBE estar en 'valid_moves'."
    )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "format": {
            "type": "object",
            "properties": { "move": {"type": "integer", "enum": legal} },
            "required": ["move"],
            "additionalProperties": False,
        },
        "stream": False,
        "options": {
            "temperature": float(temperature),
            "top_p": 1.0,
            "top_k": top_k,
            "seed": 7
        },
    }

    # ---- Logs útiles ----
    _append_log("[LLM] System prompt", system_prompt)
    _append_log("[LLM] User prompt", user_prompt)
    _append_log("[LLM] Payload (resumen)", {
        "model": model,
        "format": payload["format"],
        "options": payload["options"],
    })

    try:
        resp = requests.post(API_URL, json=payload, timeout=60)
        _append_log("[LLM] HTTP status", resp.status_code)
        if resp.status_code != 200:
            _append_log("[LLM] Respuesta no-200", resp.text)
            return None

        data = resp.json()
        _append_log("[LLM] Respuesta JSON de Ollama", data)
        content = data["message"]["content"]
        _append_log("[LLM] message.content (crudo)", content)

        parsed = json.loads(content)
        _append_log("[LLM] JSON parseado de content", parsed)
        mv = int(parsed.get("move", -1))
        _append_log("[LLM] Movimiento propuesto", mv)
    except Exception as e:
        _append_log("[LLM] EXCEPCIÓN", {"error": str(e), "trace": traceback.format_exc()})
        return None

    if mv not in legal:
        _append_log("[LLM] Movimiento inválido (fuera de 'legal')", {"mv": mv, "legal": legal})
        return None
    _append_log("[LLM] Movimiento aceptado", mv)
    return mv


# =======================
# Política por dificultad
# =======================
def choose_move(model: str, board: List[str], ai_mark: str, human_mark: str, difficulty: str) -> int:
    """
    Política sin atajos locales: SIEMPRE decide el LLM (salvo 'impossible',
    que conservamos con minimax perfecto). Si el LLM falla (error de red, etc.),
    hace un fallback mínimo a un movimiento legal aleatorio.
    """
    legal = valid_moves(board)
    if not legal:
        _append_log("[POLICY] Sin movimientos legales. Fallback 5.")
        return 5

    difficulty = (difficulty or "hard").lower()
    _append_log("[POLICY] Modo", difficulty)

    if difficulty == "impossible":
        _append_log("[POLICY] Imposible → minimax_best_move() (100% perfecto, sin LLM)")
        mv = minimax_best_move(board, ai_mark, human_mark)
        _append_log("[POLICY] minimax_best_move eligió", mv)
        return mv

    # En easy/moderate/hard: SIEMPRE LLM
    mv = call_llm(model, board, ai_mark, human_mark, mode=difficulty)
    if mv is not None:
        _append_log("[POLICY] LLM devolvió", mv)
        return mv

    # Fallback solo si hubo error del LLM (no hay cálculos tácticos locales)
    choice = random.choice(legal)
    _append_log("[POLICY] Fallback por error del LLM → aleatorio", choice)
    return choice


# =======================
# API
# =======================
@app.route("/move", methods=["POST", "OPTIONS"])
def move():
    if request.method == "OPTIONS":
        return ("", 204)

    _start_logs()  # Inicia buffer de logs por request

    data = request.get_json(force=True, silent=True) or {}
    _append_log("[/move] Request body", data)

    board = data.get("board", [])
    ai_mark = data.get("ai_mark", "X")
    human_mark = data.get("human_mark", "O")
    model = data.get("model", "gemma3:4b-it-qat")
    difficulty = data.get("difficulty", "hard")

    # Validaciones
    if not (isinstance(board, list) and len(board) == 9 and all(v in ["X","O"," "] for v in board)):
        _append_log("[/move] Error: Tablero inválido", board)
        return jsonify({"error": "Tablero inválido", "debug_log": _get_logs()}), 400
    if ai_mark not in ("X","O") or human_mark not in ("X","O") or ai_mark == human_mark:
        _append_log("[/move] Error: Marcas inválidas", {"ai_mark": ai_mark, "human_mark": human_mark})
        return jsonify({"error": "Marcas inválidas", "debug_log": _get_logs()}), 400
    if winner(board) is not None:
        _append_log("[/move] Error: Juego ya terminado", {"board": board})
        return jsonify({"error": "Juego ya terminado", "debug_log": _get_logs()}), 400

    mv = choose_move(model, board, ai_mark, human_mark, difficulty)
    _append_log("[/move] Respuesta final (move)", mv)

    return jsonify({"move": mv, "debug_log": _get_logs()})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)