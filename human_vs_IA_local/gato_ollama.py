#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Gato (Tic-Tac-Toe) vs. local LLM via Ollama (e.g., Gemma 3)
# Requirements:
#   - Python 3.8+
#   - Ollama running locally (ollama serve) on http://localhost:11434
#   - A Gemma 3 model pulled, e.g. `ollama pull gemma3:1b-it-qat` or `gemma3:4b-it-qat`
#
# Usage:
#   python gato_ollama.py --model gemma3:1b-it-qat          # play with Gemma 3 (instruction-tuned, QAT)
#   python gato_ollama.py --model gemma3:4b-it-qat --you O  # you can choose to be X or O (default O)
#   python gato_ollama.py --help
#
# Notes:
#   - The AI's output is constrained by a JSON schema, it must answer: {"move": <1..9>}
#   - The board uses positions 1..9 as:
#       1 | 2 | 3
#       4 | 5 | 6
#       7 | 8 | 9
#
import argparse
import json
import random
import sys
from typing import List, Optional

try:
    import requests
except Exception as e:
    print("Necesitas instalar 'requests': pip install requests")
    sys.exit(1)


API_URL = "http://localhost:11434/api/chat"


def render_board(board: List[str]) -> str:
    """Return a string representation of the board."""
    lines = []
    for r in range(3):
        row = []
        for c in range(3):
            i = r * 3 + c
            row.append(board[i] if board[i] != " " else str(i + 1))
        lines.append(" | ".join(row))
        if r < 2:
            lines.append("-" * 9)
    return "\n".join(lines)


def print_board(board: List[str]) -> None:
    print()
    print(render_board(board))
    print()


def winner(board: List[str]) -> Optional[str]:
    """Return 'X' or 'O' if there is a winner, 'draw' if board full, or None if game continues."""
    wins = [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),  # rows
        (0, 3, 6), (1, 4, 7), (2, 5, 8),  # cols
        (0, 4, 8), (2, 4, 6),             # diagonals
    ]
    for a, b, c in wins:
        if board[a] != " " and board[a] == board[b] == board[c]:
            return board[a]
    if all(cell != " " for cell in board):
        return "draw"
    return None


def valid_moves(board: List[str]) -> List[int]:
    return [i + 1 for i, v in enumerate(board) if v == " "]


def place(board: List[str], move: int, mark: str) -> bool:
    """Place mark ('X' or 'O') on 1..9, return True if success."""
    if move < 1 or move > 9:
        return False
    idx = move - 1
    if board[idx] != " ":
        return False
    board[idx] = mark
    return True

def call_ollama_move(model: str, board: List[str], ai_mark: str, human_mark: str, seed: int = 42) -> int:
    """
    Pide al modelo la siguiente jugada, forzando JSON y movidas legales.
    Incluye un pre-chequeo para NUNCA regalar victorias inmediatas.
    """
    def render(b):  # evita shadowing
        return render_board(b)

    def valids(b):
        return valid_moves(b)

    def winning_move(b: List[str], mark: str) -> Optional[int]:
        for m in valids(b):
            tmp = b[:]
            tmp[m-1] = mark
            if winner(tmp) == mark:
                return m
        return None

    board_text = render(board)
    legal = valids(board)

    # --- Pre-chequeo (opcional pero recomendable) ---
    # 1) Gana si puede
    mv = winning_move(board, ai_mark)
    if mv is not None:
        return mv
    # 2) Bloquea si el humano puede ganar en 1
    mv = winning_move(board, human_mark)
    if mv is not None:
        return mv
    # --- Fin pre-chequeo ---

    system_prompt = (
        "Eres un motor de Gato (Tic-Tac-Toe) que juega PERFECTO (no pierde).\n"
        f"Juegas como '{ai_mark}', el humano es '{human_mark}'.\n"
        "Selecciona SIEMPRE la jugada de valor óptimo (estrategia minimax). "
        "Si hay varias equivalentes, elige la casilla con el número más bajo.\n"
        "Prioridad EXACTA:\n"
        "  1) Ganar inmediatamente.\n"
        "  2) Bloquear victoria inmediata del rival.\n"
        "  3) Crear un fork (dos amenazas simultáneas).\n"
        "  4) Bloquear fork del rival.\n"
        "  5) Centro (5).\n"
        "  6) Esquina opuesta al rival (1↔9, 3↔7).\n"
        "  7) Cualquier esquina (1,3,7,9).\n"
        "  8) Cualquier lado (2,4,6,8).\n"
        "No muestres razonamiento ni explicaciones. Responde ÚNICAMENTE un JSON válido con la forma: {\"move\": <entero>}."
    )

    user_prompt = (
        "Estado del tablero (los números son casillas libres):\n"
        f"{board_text}\n\n"
        f"Tu marca: {ai_mark}\n"
        f"Movimientos válidos: {legal}\n"
        "Devuelve únicamente un JSON que cumpla el esquema: {\"move\": <entero>}.\n"
        "El valor de \"move\" DEBE pertenecer exactamente a la lista de 'Movimientos válidos'."
    )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        # Restringe a un movimiento legal específico
        "format": {
            "type": "object",
            "properties": {
                "move": {"type": "integer", "enum": legal}
            },
            "required": ["move"],
            "additionalProperties": False,
        },
        "stream": False,
        "options": {
            "temperature": 0.0,   # juego determinista
            "top_p": 1.0,
            "seed": seed,
            # "top_k": 1,  # opcional; a veces ayuda, a veces limita demasiado
        },
    }

    try:
        resp = requests.post(API_URL, json=payload, timeout=60)
    except Exception as e:
        print(f"[ERROR] No pude conectar con Ollama en {API_URL}. ¿Está corriendo 'ollama serve'?")
        print(e)
        return random.choice(legal)

    if resp.status_code != 200:
        print(f"[ERROR] Código HTTP {resp.status_code}: {resp.text[:200]}")
        return random.choice(legal)

    try:
        data = resp.json()
        content = data["message"]["content"]
        parsed = json.loads(content)
        mv = int(parsed.get("move", -1))
    except Exception as e:
        print(f"[WARN] Respuesta inesperada, elijo aleatoriamente. Detalle: {e}")
        return random.choice(legal)

    if mv not in legal:
        print(f"[WARN] El modelo propuso un movimiento inválido: {mv}. Elijo aleatoriamente.")
        return random.choice(legal)

    return mv


def main():
    parser = argparse.ArgumentParser(description="Jugar Gato contra un modelo local en Ollama (Gemma 3, etc.).")
    parser.add_argument("--model", default="gemma3:1b-it-qat", help="Nombre del modelo en Ollama (ej. gemma3:1b-it-qat, gemma3:4b-it-qat, gemma3:12b-it-qat)")
    parser.add_argument("--you", choices=["X", "O"], default="O", help="Tu marca (X u O). Por defecto O (comienzas).")
    args = parser.parse_args()

    human = args.you.upper()
    ai = "O" if human == "X" else "X"

    print("=== Gato (Tic-Tac-Toe) vs IA local (Ollama) ===")
    print(f"Modelo: {args.model} | Tú: {human} | IA: {ai}")
    print("Para salir, presiona Ctrl+C.\\n")

    board = [" "] * 9
    turn = "X"  # X siempre empieza

    while True:
        print_board(board)

        w = winner(board)
        if w == "draw":
            print("Empate 🤝")
            return
        elif w in ("X", "O"):
            if w == human:
                print("¡Ganaste! 🐭🎉")
            else:
                print("Gana la IA 😼")
            return

        if turn == human:
            # Humano
            valids = valid_moves(board)
            while True:
                try:
                    move = int(input(f"Tu turno ({human}). Elige {valids}: "))
                except KeyboardInterrupt:
                    print("Saliendo...")
                    return
                except Exception:
                    print("Entrada inválida. Intenta de nuevo.")
                    continue

                if move in valids and place(board, move, human):
                    break
                else:
                    print("Movimiento ilegal. Intenta de nuevo.")
        else:
            # IA
            print(f"Turno de la IA ({ai})... pensando...")
            mv = call_ollama_move(args.model, board, ai, human)
            place(board, mv, ai)
            print(f"La IA jugó en {mv}.")

        # alternar turno
        turn = "O" if turn == "X" else "X"


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Juego cancelado.")
