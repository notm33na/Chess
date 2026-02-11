import chess
import chess.svg
import time
import random
from typing import List, Tuple, Dict, Optional
import os
import platform


class ChessAI:
    """
    Chess AI using Minimax with Alpha-Beta pruning
    """

    def __init__(self, depth=3):
        self.depth = depth
        # Piece values for evaluation
        self.piece_values = {
            chess.PAWN: 100,
            chess.KNIGHT: 320,
            chess.BISHOP: 330,
            chess.ROOK: 500,
            chess.QUEEN: 900,
            chess.KING: 20000,
        }

        # Piece-square tables for positional evaluation
        self.pst = {
            chess.PAWN: [
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                50,
                50,
                50,
                50,
                50,
                50,
                50,
                50,
                10,
                10,
                20,
                30,
                30,
                20,
                10,
                10,
                5,
                5,
                10,
                25,
                25,
                10,
                5,
                5,
                0,
                0,
                0,
                20,
                20,
                0,
                0,
                0,
                5,
                -5,
                -10,
                0,
                0,
                -10,
                -5,
                5,
                5,
                10,
                10,
                -20,
                -20,
                10,
                10,
                5,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
            chess.KNIGHT: [
                -50,
                -40,
                -30,
                -30,
                -30,
                -30,
                -40,
                -50,
                -40,
                -20,
                0,
                0,
                0,
                0,
                -20,
                -40,
                -30,
                0,
                10,
                15,
                15,
                10,
                0,
                -30,
                -30,
                5,
                15,
                20,
                20,
                15,
                5,
                -30,
                -30,
                0,
                15,
                20,
                20,
                15,
                0,
                -30,
                -30,
                5,
                10,
                15,
                15,
                10,
                5,
                -30,
                -40,
                -20,
                0,
                5,
                5,
                0,
                -20,
                -40,
                -50,
                -40,
                -30,
                -30,
                -30,
                -30,
                -40,
                -50,
            ],
            chess.BISHOP: [
                -20,
                -10,
                -10,
                -10,
                -10,
                -10,
                -10,
                -20,
                -10,
                0,
                0,
                0,
                0,
                0,
                0,
                -10,
                -10,
                0,
                10,
                10,
                10,
                10,
                0,
                -10,
                -10,
                5,
                5,
                10,
                10,
                5,
                5,
                -10,
                -10,
                0,
                5,
                10,
                10,
                5,
                0,
                -10,
                -10,
                5,
                5,
                5,
                5,
                5,
                5,
                -10,
                -10,
                0,
                5,
                0,
                0,
                5,
                0,
                -10,
                -20,
                -10,
                -10,
                -10,
                -10,
                -10,
                -10,
                -20,
            ],
            chess.ROOK: [
                0,
                0,
                0,
                5,
                5,
                0,
                0,
                0,
                -5,
                0,
                0,
                0,
                0,
                0,
                0,
                -5,
                -5,
                0,
                0,
                0,
                0,
                0,
                0,
                -5,
                -5,
                0,
                0,
                0,
                0,
                0,
                0,
                -5,
                -5,
                0,
                0,
                0,
                0,
                0,
                0,
                -5,
                -5,
                0,
                0,
                0,
                0,
                0,
                0,
                -5,
                5,
                10,
                10,
                10,
                10,
                10,
                10,
                5,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
            chess.QUEEN: [
                -20,
                -10,
                -10,
                -5,
                -5,
                -10,
                -10,
                -20,
                -10,
                0,
                0,
                0,
                0,
                0,
                0,
                -10,
                -10,
                0,
                5,
                5,
                5,
                5,
                0,
                -10,
                -5,
                0,
                5,
                5,
                5,
                5,
                0,
                -5,
                0,
                0,
                5,
                5,
                5,
                5,
                0,
                -5,
                -10,
                5,
                5,
                5,
                5,
                5,
                0,
                -10,
                -10,
                0,
                5,
                0,
                0,
                0,
                0,
                -10,
                -20,
                -10,
                -10,
                -5,
                -5,
                -10,
                -10,
                -20,
            ],
            chess.KING: [
                -30,
                -40,
                -40,
                -50,
                -50,
                -40,
                -40,
                -30,
                -30,
                -40,
                -40,
                -50,
                -50,
                -40,
                -40,
                -30,
                -30,
                -40,
                -40,
                -50,
                -50,
                -40,
                -40,
                -30,
                -30,
                -40,
                -40,
                -50,
                -50,
                -40,
                -40,
                -30,
                -20,
                -30,
                -30,
                -40,
                -40,
                -30,
                -30,
                -20,
                -10,
                -20,
                -20,
                -20,
                -20,
                -20,
                -20,
                -10,
                20,
                20,
                0,
                0,
                0,
                0,
                20,
                20,
                20,
                30,
                10,
                0,
                0,
                10,
                30,
                20,
            ],
        }

        # Mirror tables for black pieces
        self.pst_mirrored = {}
        for piece, table in self.pst.items():
            self.pst_mirrored[piece] = list(reversed(table))

    def evaluate_board(self, board):
        """
        Evaluate the board position from white's perspective
        """
        if board.is_checkmate():
            return -10000 if board.turn else 10000

        if board.is_stalemate() or board.is_insufficient_material():
            return 0

        # Material value
        material = 0

        # Position value
        position = 0

        # Count material and positional value
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece:
                # Material value
                value = self.piece_values[piece.piece_type]
                if piece.color == chess.BLACK:
                    value = -value
                material += value

                # Positional value
                if piece.color == chess.WHITE:
                    position += self.pst[piece.piece_type][square]
                else:
                    position -= self.pst_mirrored[piece.piece_type][square]

        # Additional evaluation factors
        mobility = len(list(board.legal_moves)) * 10  # Mobility bonus
        if not board.turn:  # If it's black's turn, mobility is bad for white
            mobility = -mobility

        # Check and checkmate threats
        check_bonus = 0
        if board.is_check():
            check_bonus = -50 if board.turn else 50

        # Control of center
        center_control = 0
        center_squares = [chess.E4, chess.D4, chess.E5, chess.D5]
        for square in center_squares:
            # White control of center
            if board.is_attacked_by(chess.WHITE, square):
                center_control += 10
            # Black control of center
            if board.is_attacked_by(chess.BLACK, square):
                center_control -= 10

        # Development in opening
        development = 0
        if len(board.move_stack) < 10:  # Early game
            # Bonus for developed knights and bishops
            for piece_type in [chess.KNIGHT, chess.BISHOP]:
                for square in board.pieces(piece_type, chess.WHITE):
                    if square not in [chess.B1, chess.G1, chess.C1, chess.F1]:
                        development += 15
                for square in board.pieces(piece_type, chess.BLACK):
                    if square not in [chess.B8, chess.G8, chess.C8, chess.F8]:
                        development -= 15

            # Penalty for early queen movement
            queen_moved = False
            for move in board.move_stack:
                if (
                    board.piece_at(move.from_square)
                    and board.piece_at(move.from_square).piece_type == chess.QUEEN
                ):
                    if move.from_square == chess.D1 and board.turn == chess.WHITE:
                        development -= 30
                    elif move.from_square == chess.D8 and board.turn == chess.BLACK:
                        development += 30

        # Pawn structure (simplified)
        pawn_structure = 0
        # Doubled pawns penalty
        for file in range(8):
            white_pawns = 0
            black_pawns = 0
            for rank in range(8):
                square = rank * 8 + file
                piece = board.piece_at(square)
                if piece and piece.piece_type == chess.PAWN:
                    if piece.color == chess.WHITE:
                        white_pawns += 1
                    else:
                        black_pawns += 1

            if white_pawns > 1:
                pawn_structure -= 20 * (white_pawns - 1)  # Penalty for doubled pawns
            if black_pawns > 1:
                pawn_structure += 20 * (black_pawns - 1)

        # Calculate the final evaluation
        evaluation = (
            material
            + position
            + mobility
            + check_bonus
            + center_control
            + development
            + pawn_structure
        )

        return evaluation

    def minimax(self, board, depth, alpha, beta, maximizing_player):
        """
        Minimax algorithm with alpha-beta pruning
        """
        if depth == 0 or board.is_game_over():
            return self.evaluate_board(board), None

        if maximizing_player:
            max_eval = float("-inf")
            best_move = None
            for move in board.legal_moves:
                board.push(move)
                eval_score, _ = self.minimax(board, depth - 1, alpha, beta, False)
                board.pop()

                if eval_score > max_eval:
                    max_eval = eval_score
                    best_move = move

                alpha = max(alpha, eval_score)
                if beta <= alpha:
                    break  # Beta cutoff

            return max_eval, best_move
        else:
            min_eval = float("inf")
            best_move = None
            for move in board.legal_moves:
                board.push(move)
                eval_score, _ = self.minimax(board, depth - 1, alpha, beta, True)
                board.pop()

                if eval_score < min_eval:
                    min_eval = eval_score
                    best_move = move

                beta = min(beta, eval_score)
                if beta <= alpha:
                    break  # Alpha cutoff

            return min_eval, best_move

    def get_best_move(self, board):
        """
        Get the best move using minimax with alpha-beta pruning
        """
        # Use iterative deepening to get quicker responses for easier positions
        best_move = None
        start_time = time.time()
        max_time = 5  # Maximum time in seconds

        # Always have at least one move ready
        _, preliminary_move = self.minimax(
            board, 1, float("-inf"), float("inf"), board.turn == chess.WHITE
        )
        best_move = preliminary_move

        for current_depth in range(2, self.depth + 1):
            if time.time() - start_time > max_time:
                break

            try:
                _, move = self.minimax(
                    board,
                    current_depth,
                    float("-inf"),
                    float("inf"),
                    board.turn == chess.WHITE,
                )
                if move:
                    best_move = move
            except TimeoutError:
                break

        return best_move


class ChessGame:
    """
    Chess game with command-line interface
    """

    def __init__(self, player_color=chess.WHITE, ai_depth=3):
        self.board = chess.Board()
        self.ai = ChessAI(depth=ai_depth)
        self.player_color = player_color
        self.move_history = []

    def clear_screen(self):
        """Clear the console screen"""
        os.system("cls" if platform.system() == "Windows" else "clear")

    def print_board(self):
        """Print the chess board to the console"""
        self.clear_screen()
        print("\n  Chess Game\n")

        # Print column labels
        print("    a b c d e f g h")
        print("  +-----------------+")

        # Print board with row labels
        for i in range(8):
            row_num = 8 - i
            row = []
            for j in range(8):
                square = chess.square(j, 7 - i)
                piece = self.board.piece_at(square)
                if piece:
                    # Convert to Unicode chess symbols
                    symbols = {
                        "P": "♙",
                        "N": "♘",
                        "B": "♗",
                        "R": "♖",
                        "Q": "♕",
                        "K": "♔",
                        "p": "♟",
                        "n": "♞",
                        "b": "♝",
                        "r": "♜",
                        "q": "♛",
                        "k": "♚",
                    }
                    row.append(symbols[piece.symbol()])
                else:
                    # Alternate square colors
                    row.append("·" if (i + j) % 2 else " ")

            print(f"{row_num} | {' '.join(row)} | {row_num}")

        print("  +-----------------+")
        print("    a b c d e f g h\n")

        # Print move history
        if self.move_history:
            print("Move history:")
            for i, move in enumerate(self.move_history, 1):
                turn = "White" if i % 2 == 1 else "Black"
                print(f"{i}. {turn}: {move}")

        # Print game status
        if self.board.is_check():
            print("\nCHECK!")

        if self.board.is_checkmate():
            winner = "Black" if self.board.turn == chess.WHITE else "White"
            print(f"\nCHECKMATE! {winner} wins!")
        elif self.board.is_stalemate():
            print("\nSTALEMATE! The game is a draw.")
        elif self.board.is_insufficient_material():
            print("\nDRAW due to insufficient material.")
        elif self.board.is_seventyfive_moves():
            print("\nDRAW due to 75-move rule.")
        elif self.board.is_fivefold_repetition():
            print("\nDRAW due to fivefold repetition.")

        print(f"\nTurn: {'White' if self.board.turn == chess.WHITE else 'Black'}")

    def is_fool_mate(self):
        """Check if the game ended in Fool's Mate (checkmate in 2 moves)"""
        return self.board.is_checkmate() and len(self.board.move_stack) <= 4

    def is_scholar_mate(self):
        """Check if the game ended in Scholar's Mate (checkmate in 4 moves)"""
        if self.board.is_checkmate() and len(self.board.move_stack) <= 8:
            # Simplified check: queen involved in checkmate in 4 moves or less
            last_move = self.board.peek()
            piece = self.board.piece_at(last_move.to_square)
            return piece and piece.piece_type == chess.QUEEN
        return False

    def explain_special_moves(self, move):
        """Provide explanation for special moves"""
        explanation = []

        # Check for castling
        if self.board.is_castling(move):
            if chess.square_file(move.to_square) == 6:  # Kingside
                explanation.append("Kingside castling (O-O)")
            else:  # Queenside
                explanation.append("Queenside castling (O-O-O)")

        # Check for en passant
        if self.board.is_en_passant(move):
            explanation.append("En passant capture")

        # Check for promotion
        if move.promotion:
            promotion_pieces = {
                chess.QUEEN: "Queen",
                chess.ROOK: "Rook",
                chess.BISHOP: "Bishop",
                chess.KNIGHT: "Knight",
            }
            explanation.append(f"Pawn promotion to {promotion_pieces[move.promotion]}")

        # Check for check, checkmate, stalemate
        self.board.push(move)

        if self.board.is_check():
            explanation.append("Check")

        if self.board.is_checkmate():
            explanation.append("Checkmate")
            if self.is_fool_mate():
                explanation.append("Fool's Mate (fastest possible checkmate)")
            elif self.is_scholar_mate():
                explanation.append(
                    "Scholar's Mate (quick checkmate with queen and bishop)"
                )

        if self.board.is_stalemate():
            explanation.append("Stalemate (draw)")

        self.board.pop()

        # Check for pins, forks, and skewers
        # This is a simplified detection
        if move in self.detect_tactical_motifs():
            tacticals = self.detect_tactical_motifs()[move]
            for tactical in tacticals:
                explanation.append(tactical)

        return explanation

    def detect_tactical_motifs(self):
        """
        Detect tactical motifs like pins, forks, and skewers
        Returns a dict mapping moves to their tactical significance
        """
        tactical_moves = {}

        for move in self.board.legal_moves:
            tacticals = []
            from_piece = self.board.piece_at(move.from_square)

            if not from_piece:
                continue

            # Push move to analyze resulting position
            self.board.push(move)

            # Fork detection (one piece attacks multiple enemy pieces)
            attacked_pieces = []
            for square in chess.SQUARES:
                attacked_piece = self.board.piece_at(square)
                if (
                    attacked_piece
                    and attacked_piece.color != from_piece.color
                    and self.board.is_attacked_by(from_piece.color, square)
                ):
                    attacked_pieces.append((square, attacked_piece))

            if len(attacked_pieces) >= 2:
                piece_names = [
                    self.get_piece_name(p[1].piece_type) for p in attacked_pieces
                ]
                tacticals.append(
                    f"Fork: {self.get_piece_name(from_piece.piece_type)} attacking {' and '.join(piece_names)}"
                )

            # Pin and skewer detection (simplified)
            # A pin is when a piece can't move because it would expose a more valuable piece
            # A skewer is similar but the more valuable piece is in front

            # Pop the move to restore board
            self.board.pop()

            if tacticals:
                tactical_moves[move] = tacticals

        return tactical_moves

    def get_piece_name(self, piece_type):
        """Convert piece type to name"""
        names = {
            chess.PAWN: "Pawn",
            chess.KNIGHT: "Knight",
            chess.BISHOP: "Bishop",
            chess.ROOK: "Rook",
            chess.QUEEN: "Queen",
            chess.KING: "King",
        }
        return names.get(piece_type, "piece")

    def play(self):
        """Main game loop"""
        self.print_board()

        while not self.board.is_game_over():
            if self.board.turn == self.player_color:
                # Player's turn
                move_input = input(
                    "Enter your move (e.g., 'e2e4') or 'help' for commands: "
                )

                if move_input.lower() == "help":
                    print("\nCommands:")
                    print("  'moves' - Show all legal moves")
                    print("  'resign' - Resign the game")
                    print("  'undo' - Take back the last move (both yours and AI's)")
                    print("  'e2e4' - Make a move using algebraic notation\n")
                    continue

                if move_input.lower() == "moves":
                    print("\nLegal moves:")
                    for move in self.board.legal_moves:
                        print(f"  {move.uci()} - {move}")
                    print()
                    continue

                if move_input.lower() == "resign":
                    print("You resigned. Computer wins!")
                    break

                if move_input.lower() == "undo":
                    if len(self.board.move_stack) >= 2:
                        self.board.pop()  # Remove AI's move
                        self.board.pop()  # Remove player's move
                        if len(self.move_history) >= 2:
                            self.move_history = self.move_history[:-2]
                        self.print_board()
                    else:
                        print("Cannot undo any further.")
                    continue

                try:
                    # Try to parse as UCI
                    move = chess.Move.from_uci(move_input)
                    if move not in self.board.legal_moves:
                        raise ValueError("Illegal move")

                    # Get explanation for special moves
                    explanations = self.explain_special_moves(move)

                    # Make the move
                    self.board.push(move)
                    self.move_history.append(move.uci())

                    # Print any explanations
                    if explanations:
                        print(f"\nMove notes: {', '.join(explanations)}")
                        input("Press Enter to continue...")

                except ValueError:
                    print("Invalid move! Please try again.")
                    continue
            else:
                # AI's turn
                print("Computer is thinking...")
                ai_move = self.ai.get_best_move(self.board)

                if ai_move:
                    # Get explanation for special moves
                    explanations = self.explain_special_moves(ai_move)

                    # Make the move
                    self.board.push(ai_move)
                    self.move_history.append(ai_move.uci())
                    print(f"Computer moves: {ai_move.uci()}")

                    # Print any explanations
                    if explanations:
                        print(f"Move notes: {', '.join(explanations)}")
                        input("Press Enter to continue...")
                else:
                    print("Computer couldn't find a legal move!")

            self.print_board()

        # Game over
        if self.board.is_checkmate():
            winner = "Computer" if self.board.turn == self.player_color else "Player"
            print(f"Checkmate! {winner} wins!")
        elif self.board.is_stalemate():
            print("Stalemate! The game is a draw.")
        elif self.board.is_insufficient_material():
            print("Draw due to insufficient material.")
        elif self.board.is_seventyfive_moves():
            print("Draw due to 75-move rule.")
        elif self.board.is_fivefold_repetition():
            print("Draw due to fivefold repetition.")


def main():
    """Main function to start the chess game"""
    print("Welcome to Chess Game!")
    print("1. Play as White")
    print("2. Play as Black")
    choice = input("Choose your color (1/2): ")

    player_color = chess.WHITE if choice != "2" else chess.BLACK

    print("\nSelect AI difficulty:")
    print("1. Easy (depth 2)")
    print("2. Medium (depth 3)")
    print("3. Hard (depth 4)")
    difficulty = input("Choose difficulty (1/2/3): ")

    depth = 2
    if difficulty == "2":
        depth = 3
    elif difficulty == "3":
        depth = 4

    game = ChessGame(player_color=player_color, ai_depth=depth)
    game.play()


if __name__ == "__main__":
    main()
