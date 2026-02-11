# Chess AI

A command-line chess game with an AI opponent that uses **minimax with alpha–beta pruning**. You can play as White or Black and choose AI difficulty (search depth).

## Features

- **Human vs AI** – Play as White or Black; the AI uses minimax + alpha–beta pruning
- **Difficulty levels** – Easy (depth 2), Medium (depth 3), Hard (depth 4)
- **Board evaluation** – Material values plus piece-square tables (PST) for positional scoring
- **Draw detection** – Stalemate, insufficient material, 75-move rule, fivefold repetition
- **UCI-style move input** – Enter moves in standard notation (e.g. `e2e4`)

## Project structure

| Path    | Description                                                        |
| ------- | ------------------------------------------------------------------ |
| `ai.py` | Chess AI (`ChessAI`), game loop (`ChessGame`), and CLI entry point |

## Requirements

- Python 3.x
- `python-chess` – board representation, legal moves, and game rules

Install with:

```bash
pip install python-chess
```

## How to run

From the **chess** folder:

```bash
cd chess
python ai.py
```

On startup you’ll be asked to:

1. **Choose your color** – Play as White (1) or Black (2)
2. **Choose AI difficulty** – Easy (1), Medium (2), or Hard (3)

Then play by entering moves in coordinate notation (e.g. `e2e4` for e2→e4). The program will prompt you when it’s your turn and display the board and game result (checkmate/draw).

## Technical notes

- **Search**: Minimax with alpha–beta pruning to reduce the number of positions evaluated
- **Evaluation**: Material (piece values) + piece-square tables for pawns, knights, bishops, rooks, queen, and king
- **Board**: Uses the `chess` library for legal moves, check detection, and draw rules

## License / context

Part of the AI course portfolio (see root `README.md`).
