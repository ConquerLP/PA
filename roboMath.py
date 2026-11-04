import numpy as np
import scipy as sp


def calculate_path(polynomial_pieces: np.ndarray, total_length: float):
    a = 0
    
    
    
    
def make_polynomials(polynomial_pieces: np.ndarray, total_length: float):
    cleaned_pieces = polynomial_pieces[2:-2]

    polynomials_x = []
    polynomials_y = []

    for piece in cleaned_pieces:
        polynomials_x.append(Polynomial(piece[1:5]))
        polynomials_y.append(Polynomial(piece[5:9]))

    return polynomials_x, polynomials_y
    
def calculate_boundries(polynomial_pieces: np.ndarray, total_length: float):
    boundaries = polynomial_pieces[2:-1, 0] - 0.15
    seam_length = total_length - 0.30
    return boundaries, seam_length
    