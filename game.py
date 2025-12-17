import pygame
import sys
import random
import numpy as np

# constants
ROWS = 6
COLS = 7
SQUARE_SIZE = 100
WIDTH = COLS * SQUARE_SIZE
HEIGHT = (ROWS + 1) * SQUARE_SIZE
RADIUS = int(SQUARE_SIZE / 2 - 5)

# UI details
BLUE = (25, 45, 85)
DARK_BLUE = (15, 25, 50)
BLACK = (0, 0, 0)
RED = (230, 74, 93)
YELLOW = (251, 188, 5)
WHITE = (255, 255, 255)
LIGHT_GRAY = (220, 220, 220)

WIN_SCORE = 1000000
LOSS_SCORE = -1000000

def create_board():
    """
    Creates an empty Connect Four board.
    Returns: 6x7 NumPy array filled with zeros
    """
    board = np.zeros((ROWS, COLS))
    return board

def drop_piece(board, row, col, piece):
    """
    Places a piece at the specified position on the board.
    Input: board (NumPy array), row (int), col (int), piece (int: 1 or 2)
    Output: None (modifies board in place)
    """
    board[row][col] = piece

def is_valid_location(board, col):
    """
    Checks if a column has available space.
    Input: board (NumPy array), col (int)
    Output: bool (True if top row is empty)
    """
    return board[ROWS - 1][col] == 0

def get_next_open_row(board, col):
    """
    Finds the lowest empty row in a column.
    Input: board (NumPy array), col (int)
    Output: int (row index)
    """
    for r in range(ROWS):
        if board[r][col] == 0:
            return r

def winning_move(board, piece):
    """
    Checks if a player has four discs in a row.
    Input: board (NumPy array), piece (int: 1 or 2)
    Output: bool (True if four in a row found)
    """
    # horizontal
    for c in range(COLS - 3):
        for r in range(ROWS):
            if board[r][c] == piece and board[r][c+1] == piece and board[r][c+2] == piece and board[r][c+3] == piece:
                return True
    
    # vertical
    for c in range(COLS):
        for r in range(ROWS - 3):
            if board[r][c] == piece and board[r+1][c] == piece and board[r+2][c] == piece and board[r+3][c] == piece:
                return True
    
    # positive diagonal
    for c in range(COLS - 3):
        for r in range(ROWS - 3):
            if board[r][c] == piece and board[r+1][c+1] == piece and board[r+2][c+2] == piece and board[r+3][c+3] == piece:
                return True
    
    # negative diagonal
    for c in range(COLS - 3):
        for r in range(3, ROWS):
            if board[r][c] == piece and board[r-1][c+1] == piece and board[r-2][c+2] == piece and board[r-3][c+3] == piece:
                return True

def get_valid_locations(board):
    """
    Gets all columns with available space.
    Input: board (NumPy array)
    Output: list of valid column indices
    """
    valid_locations = []
    for col in range(COLS):
        if is_valid_location(board, col):
            valid_locations.append(col)
    return valid_locations

def is_terminal_node(board):
    """
    Checks if the game has ended.
    Input: board (NumPy array)
    Output: bool (True if win or draw)
    """
    return winning_move(board, 1) or winning_move(board, 2) or len(get_valid_locations(board)) == 0

# helper for score_position
def evaluate_window(window, piece):
    """
    Scores a four-cell window based on piece configuration.
    Input: window (list of 4 ints), piece (int: 1 or 2)
    Output: int (score for the window)
    """
    score = 0
    opponent_piece = 1 if piece == 2 else 2
    
    if window.count(piece) == 4:
        score += 100
    elif window.count(piece) == 3 and window.count(0) == 1:
        score += 5
    elif window.count(piece) == 2 and window.count(0) == 2:
        score += 2
    
    if window.count(opponent_piece) == 3 and window.count(0) == 1:
        score -= 4
    
    return score

# heuristic
def score_position(board, piece):
    """
    Evaluates the board position using heuristic function.
    Input: board (NumPy array), piece (int: 1 or 2)
    Output: int (higher score favors the piece)
    """
    score = 0
    
    # score center column
    center_count = 0
    for i in list(board[:, COLS//2]):
        if int(i) == piece:
            center_count += 1
    score += center_count * 3
    
    # score horizontal
    for r in range(ROWS):
        row_array = []
        for val in list(board[r, :]):
            row_array.append(int(val))
        for c in range(COLS - 3):
            window = row_array[c:c+4]
            score += evaluate_window(window, piece)
    
    # score vertical
    for c in range(COLS):
        col_array = []
        for val in list(board[:, c]):
            col_array.append(int(val))
        for r in range(ROWS - 3):
            window = col_array[r:r+4]
            score += evaluate_window(window, piece)
    
    # score positive diagonal
    for r in range(ROWS - 3):
        for c in range(COLS - 3):
            window = [board[r+i][c+i] for i in range(4)]
            score += evaluate_window(window, piece)
    
    # score negative diagonal
    for r in range(3, ROWS):
        for c in range(COLS - 3):
            window = [board[r-i][c+i] for i in range(4)]
            score += evaluate_window(window, piece)
    
    return score

def minimax(board, depth, alpha, beta, maximizing_player):
    """
    Finds the best move using minimax algorithm with alpha-beta pruning.
    Input: board (NumPy array), depth (int), alpha (float), beta (float), maximizing_player (bool)
    Output: tuple (best column, minimax score)
    """
    valid_locations = get_valid_locations(board)
    is_terminal = is_terminal_node(board)
    
    if depth == 0 or is_terminal:
        if is_terminal:
            if winning_move(board, 2):
                return (None, WIN_SCORE)
            elif winning_move(board, 1):
                return (None, LOSS_SCORE)
            else:  # no more valid moves
                return (None, 0)
        else:  # depth is zero
            return (None, score_position(board, 2))
    
    if maximizing_player:
        value = -float('inf')
        column = random.choice(valid_locations)
        for col in valid_locations:
            row = get_next_open_row(board, col)
            b_copy = board.copy()
            drop_piece(b_copy, row, col, 2)
            new_score = minimax(b_copy, depth-1, alpha, beta, False)[1]
            if new_score > value:
                value = new_score
                column = col
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return column, value
    
    else:  # minimizing player
        value = float('inf')
        column = random.choice(valid_locations)
        for col in valid_locations:
            row = get_next_open_row(board, col)
            b_copy = board.copy()
            drop_piece(b_copy, row, col, 1)
            new_score = minimax(b_copy, depth-1, alpha, beta, True)[1]
            if new_score < value:
                value = new_score
                column = col
            beta = min(beta, value)
            if alpha >= beta:
                break
        return column, value

# UI for the game board
def draw_board(board, screen):
    """
    Renders the board to the pygame screen.
    Input: board (NumPy array), screen (pygame surface)
    Output: None (updates display)
    """
    for c in range(COLS):
        for r in range(ROWS):
            pygame.draw.rect(screen, BLUE, (c * SQUARE_SIZE, r * SQUARE_SIZE + SQUARE_SIZE, SQUARE_SIZE, SQUARE_SIZE))
            pygame.draw.circle(screen, BLACK, (int(c * SQUARE_SIZE + SQUARE_SIZE / 2), int(r * SQUARE_SIZE + SQUARE_SIZE + SQUARE_SIZE / 2)), RADIUS)
    
    for c in range(COLS):
        for r in range(ROWS):
            if board[r][c] == 1:
                pygame.draw.circle(screen, RED, (int(c * SQUARE_SIZE + SQUARE_SIZE / 2), HEIGHT - int(r * SQUARE_SIZE + SQUARE_SIZE / 2)), RADIUS)
            elif board[r][c] == 2:
                pygame.draw.circle(screen, YELLOW, (int(c * SQUARE_SIZE + SQUARE_SIZE / 2), HEIGHT - int(r * SQUARE_SIZE + SQUARE_SIZE / 2)), RADIUS)
    
    pygame.display.update()

def main():
    """
    Runs the Connect Four game with pygame interface.
    Input: None
    Output: None
    """
    board = create_board()
    game_over = False
    turn = 0
    
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption('Connect Four')
    clock = pygame.time.Clock()
    draw_board(board, screen)
    font = pygame.font.SysFont("verdana", 75)
    
    while not game_over:
        clock.tick(60)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                sys.exit()
            
            if event.type == pygame.MOUSEMOTION and turn == 0:
                pygame.draw.rect(screen, BLACK, (0, 0, WIDTH, SQUARE_SIZE))
                posx = event.pos[0]
                pygame.draw.circle(screen, RED, (posx, int(SQUARE_SIZE / 2)), RADIUS)
                pygame.display.update()
            
            if event.type == pygame.MOUSEBUTTONDOWN and turn == 0:
                pygame.draw.rect(screen, BLACK, (0, 0, WIDTH, SQUARE_SIZE))
                
                # player 1 (human)
                posx = event.pos[0]
                col = int(posx / SQUARE_SIZE)
                
                if is_valid_location(board, col):
                    row = get_next_open_row(board, col)
                    drop_piece(board, row, col, 1)
                    
                    if winning_move(board, 1):
                        label = font.render("Player 1 wins!", 1, RED)
                        screen.blit(label, (40, 10))
                        game_over = True
                    elif len(get_valid_locations(board)) == 0:
                        label = font.render("Draw!", 1, RED)
                        screen.blit(label, (180, 10))
                        game_over = True
                    
                    turn += 1
                    turn = turn % 2
                    
                    draw_board(board, screen)
        
        # player 2 (ai)
        if turn == 1 and not game_over:
            col, minimax_score = minimax(board, 5, -np.inf, np.inf, True)
            
            if col is not None and is_valid_location(board, col):
                pygame.time.wait(500)
                row = get_next_open_row(board, col)
                drop_piece(board, row, col, 2)
                
                if winning_move(board, 2):
                    label = font.render("Player 2 wins!", 1, YELLOW)
                    screen.blit(label, (40, 10))
                    game_over = True
                elif len(get_valid_locations(board)) == 0:
                    label = font.render("Draw!", 1, YELLOW)
                    screen.blit(label, (180, 10))
                    game_over = True
                
                draw_board(board, screen)
                turn += 1
                turn = turn % 2
        
        if game_over:
            pygame.time.wait(3000)

if __name__ == "__main__":
    main()