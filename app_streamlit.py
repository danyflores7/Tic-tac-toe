# app_streamlit.py
import os, time
from types import SimpleNamespace
import streamlit as st

import ai_vs_ai_tictactoe_patched as core

st.set_page_config(page_title="AI vs AI Tic-Tac-Toe", page_icon="🎮", layout="centered")

# --- Estilos del tablero ---
st.markdown("""
<style>
.board {
  display: grid;
  grid-template-columns: repeat(3, 100px);
  grid-template-rows: repeat(3, 100px);
  gap: 8px;
  margin: 10px 0 20px 0;
}
.cell {
  display:flex; align-items:center; justify-content:center;
  font-size: 48px; font-weight: 800;
  border-radius: 16px; border: 1px solid #ddd;
  background: #f9f9fb;
  box-shadow: 0 1px 3px rgba(0,0,0,.06);
}
.cell.x { color: #2563eb; }   /* azul */
.cell.o { color: #dc2626; }   /* rojo */
.meta { font-size: 0.9rem; color:#666; }
.logbox { max-height: 260px; overflow:auto; padding:.5rem .75rem; background:#0b1021; color:#c9d1ff; border-radius:12px; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;}
</style>
""", unsafe_allow_html=True)

st.title("AI vs AI — Tic-Tac-Toe")
st.caption("Elige modelos y observa la partida en tiempo real.")

with st.sidebar:
    st.header("⚙️ Configuración")
    player_x = st.selectbox("Jugador X", ["gemini","deepseek","openai"], index=0)
    player_o = st.selectbox("Jugador O", ["gemini","deepseek","openai"], index=1)
    referee  = st.selectbox("Árbitro",   ["gemini","deepseek","openai"], index=0)

    st.divider()
    st.subheader("Modelos")
    gemini_model  = st.text_input("Gemini model",  os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    deepseek_model= st.text_input("DeepSeek model",os.getenv("DEEPSEEK_MODEL","deepseek-chat"))
    openai_model  = st.text_input("OpenAI model",  os.getenv("OPENAI_MODEL","gpt-5-mini"))

    st.divider()
    min_schema = st.toggle("Schema mínimo (recomendado)", value=True)
    temperature= st.number_input("Temperature", value=0.0, min_value=0.0, max_value=1.5, step=0.1)
    sleep_secs = st.slider("Pausa entre turnos", min_value=0.0, max_value=3.0, value=1.0, step=0.1)
    max_turns  = st.slider("Máx. turnos", min_value=5, max_value=20, value=20, step=1)
    require_o  = st.toggle("Abortar si O falla", value=False)

    st.divider()
    st.subheader("Estrategia de Prompt (Jugadores)")
    prompt_mode_label = st.radio("Modo", ["Simple", "Perfecto (minimax)"], index=0, horizontal=True)
    prompt_mode = "perfect" if "Perfecto" in prompt_mode_label else "simple"

    st.divider()
    st.markdown("**Claves (env vars)**")
    st.caption("Asegúrate de exportar GEMINI_API_KEY / DEEPSEEK_API_KEY / OPENAI_API_KEY antes de arrancar.")

start = st.button("▶️ Iniciar partida", type="primary")

board_ph = st.empty()
status_ph = st.empty()
log_ph = st.empty()

def render_board(board):
    # board: lista de 9 con "X", "O" o " "
    cell_html = []
    for i, v in enumerate(board):
        cls = "cell"
        if v == "X": cls += " x"
        if v == "O": cls += " o"
        text = v if v in ("X","O") else "&nbsp;"
        cell_html.append(f'<div class="{cls}">{text}</div>')
    html = '<div class="board">' + "".join(cell_html) + "</div>"
    board_ph.markdown(html, unsafe_allow_html=True)

def append_log(lines):
    if isinstance(lines, str):
        lines = [lines]
    old = st.session_state.get("log", [])
    old.extend(lines)
    st.session_state["log"] = old
    log_ph.markdown('<div class="logbox">' + "<br/>".join(old[-200:]) + "</div>", unsafe_allow_html=True)

# Estado inicial UI
if "log" not in st.session_state:
    st.session_state["log"] = []

# Acción: iniciar
if start:
    # construir args como el parser de tu script
    args = SimpleNamespace(
        player_x=player_x, player_o=player_o, referee=referee,
        gemini_model=gemini_model, deepseek_model=deepseek_model, openai_model=openai_model,
        max_turns=max_turns, temperature=float(temperature),
        min_schema=bool(min_schema), sleep_between_turns=float(sleep_secs),
        require_real_o=bool(require_o),
        prompt_mode=prompt_mode  # NEW
    )

    append_log([f"--- Nueva partida ---",
                f"X={player_x}  O={player_o}  Ref={referee}",
                f"Models: Gemini={gemini_model} | DeepSeek={deepseek_model} | OpenAI={openai_model}",
                f"Prompt mode: {prompt_mode}"])

    # correr el generador
    for ev in core.run_match_stream(args):
        etype = ev.get("event")
        state = ev.get("state")
        msg   = ev.get("msg","")
        if state and "board" in state:
            render_board(state["board"])
        if etype == "init":
            status_ph.markdown(f"**Turno:** {state.get('turn')} • **Siguiente:** {state.get('next_player')} • **Estado:** {state.get('status')}")
        elif etype == "turn":
            status_ph.markdown(f"**Turno:** {state.get('turn')} • **Siguiente:** {state.get('next_player')} • **Estado:** {state.get('status')}")
        elif etype == "final":
            status_ph.markdown(f"**Final:** {state.get('status')} — **Ganador:** {state.get('winner')}")
        elif etype == "error":
            status_ph.error(msg)

        if msg:
            append_log(msg)

        # permitir que UI se refresque suavemente
        time.sleep(0.05)

    append_log("--- Fin de partida ---")




# # app_streamlit.py
# import os, time
# from types import SimpleNamespace
# import streamlit as st

# import ai_vs_ai_tictactoe as core

# st.set_page_config(page_title="AI vs AI Tic-Tac-Toe", page_icon="🎮", layout="centered")

# # --- Estilos del tablero ---
# st.markdown("""
# <style>
# .board {
#   display: grid;
#   grid-template-columns: repeat(3, 100px);
#   grid-template-rows: repeat(3, 100px);
#   gap: 8px;
#   margin: 10px 0 20px 0;
# }
# .cell {
#   display:flex; align-items:center; justify-content:center;
#   font-size: 48px; font-weight: 800;
#   border-radius: 16px; border: 1px solid #ddd;
#   background: #f9f9fb;
#   box-shadow: 0 1px 3px rgba(0,0,0,.06);
# }
# .cell.x { color: #2563eb; }   /* azul */
# .cell.o { color: #dc2626; }   /* rojo */
# .meta { font-size: 0.9rem; color:#666; }
# .logbox { max-height: 260px; overflow:auto; padding:.5rem .75rem; background:#0b1021; color:#c9d1ff; border-radius:12px; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;}
# </style>
# """, unsafe_allow_html=True)

# st.title("AI vs AI — Tic-Tac-Toe")
# st.caption("Elige modelos y observa la partida en tiempo real.")

# with st.sidebar:
#     st.header("⚙️ Configuración")
#     player_x = st.selectbox("Jugador X", ["gemini","deepseek","openai"], index=0)
#     player_o = st.selectbox("Jugador O", ["gemini","deepseek","openai"], index=1)
#     referee  = st.selectbox("Árbitro",   ["gemini","deepseek","openai"], index=0)

#     st.divider()
#     st.subheader("Modelos")
#     gemini_model  = st.text_input("Gemini model",  os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
#     deepseek_model= st.text_input("DeepSeek model",os.getenv("DEEPSEEK_MODEL","deepseek-chat"))
#     openai_model  = st.text_input("OpenAI model",  os.getenv("OPENAI_MODEL","gpt-5-mini"))

#     st.divider()
#     min_schema = st.toggle("Schema mínimo (recomendado)", value=True)
#     temperature= st.number_input("Temperature", value=0.0, min_value=0.0, max_value=1.5, step=0.1)
#     sleep_secs = st.slider("Pausa entre turnos", min_value=0.0, max_value=3.0, value=1.0, step=0.1)
#     max_turns  = st.slider("Máx. turnos", min_value=5, max_value=20, value=20, step=1)
#     require_o  = st.toggle("Abortar si O falla", value=False)

#     st.divider()
#     st.markdown("**Claves (env vars)**")
#     st.caption("Asegúrate de exportar GEMINI_API_KEY / DEEPSEEK_API_KEY / OPENAI_API_KEY antes de arrancar.")

# start = st.button("▶️ Iniciar partida", type="primary")

# board_ph = st.empty()
# status_ph = st.empty()
# log_ph = st.empty()

# def render_board(board):
#     # board: lista de 9 con "X", "O" o " "
#     cell_html = []
#     for i, v in enumerate(board):
#         cls = "cell"
#         if v == "X": cls += " x"
#         if v == "O": cls += " o"
#         text = v if v in ("X","O") else "&nbsp;"
#         cell_html.append(f'<div class="{cls}">{text}</div>')
#     html = '<div class="board">' + "".join(cell_html) + "</div>"
#     board_ph.markdown(html, unsafe_allow_html=True)

# def append_log(lines):
#     if isinstance(lines, str):
#         lines = [lines]
#     old = st.session_state.get("log", [])
#     old.extend(lines)
#     st.session_state["log"] = old
#     log_ph.markdown('<div class="logbox">' + "<br/>".join(old[-200:]) + "</div>", unsafe_allow_html=True)

# # Estado inicial UI
# if "log" not in st.session_state:
#     st.session_state["log"] = []

# # Acción: iniciar
# if start:
#     # construir args como el parser de tu script
#     args = SimpleNamespace(
#         player_x=player_x, player_o=player_o, referee=referee,
#         gemini_model=gemini_model, deepseek_model=deepseek_model, openai_model=openai_model,
#         max_turns=max_turns, temperature=float(temperature),
#         min_schema=bool(min_schema), sleep_between_turns=float(sleep_secs),
#         require_real_o=bool(require_o)
#     )

#     append_log([f"--- Nueva partida ---",
#                 f"X={player_x}  O={player_o}  Ref={referee}",
#                 f"Models: Gemini={gemini_model} | DeepSeek={deepseek_model} | OpenAI={openai_model}"])

#     # correr el generador
#     for ev in core.run_match_stream(args):
#         etype = ev.get("event")
#         state = ev.get("state")
#         msg   = ev.get("msg","")
#         if state and "board" in state:
#             render_board(state["board"])
#         if etype == "init":
#             status_ph.markdown(f"**Turno:** {state.get('turn')} • **Siguiente:** {state.get('next_player')} • **Estado:** {state.get('status')}")
#         elif etype == "turn":
#             status_ph.markdown(f"**Turno:** {state.get('turn')} • **Siguiente:** {state.get('next_player')} • **Estado:** {state.get('status')}")
#         elif etype == "final":
#             status_ph.markdown(f"**Final:** {state.get('status')} — **Ganador:** {state.get('winner')}")
#         elif etype == "error":
#             status_ph.error(msg)

#         if msg:
#             append_log(msg)

#         # permitir que UI se refresque suavemente
#         time.sleep(0.05)

#     append_log("--- Fin de partida ---")
