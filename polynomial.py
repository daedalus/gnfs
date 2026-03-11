"""
Polynomial selection for GNFS.

Contains:
- Polynomial: Represents f(x) = ax^2 + bx + c
- PolynomialSelector: Selects and optimizes polynomials
- Murphy E-score computation for polynomial quality
"""

import math
import random
from typing import List, Optional

from utils import is_prime, mod_sqrt


class Polynomial:
    """Represents a polynomial f(x) = ax^2 + bx + c for GNFS."""
    
    def __init__(self, a: int, b: int, c: int, n: int):
        self.a = a
        self.b = b
        self.c = c
        self.n = n
        self.d = self.b * self.b - 4 * self.a * self.c
        self.m = self.n // self.a if self.a != 0 else 0
        
    def evaluate_rational(self, x: int) -> int:
        """Evaluate rational side: (a*x + b)^2 - n"""
        val = self.a * x + self.b
        return val * val - self.n
    
    def evaluate_algebraic(self, x: int) -> int:
        """Evaluate algebraic side: a*x^2 + b*x + c"""
        return self.a * x * x + self.b * x + self.c
    
    @property
    def skewness(self) -> float:
        """Compute skewness of the polynomial."""
        if self.a == 0:
            return float('inf')
        return abs(self.a) ** (1/3)
    
    def __repr__(self) -> str:
        return f"Polynomial(a={self.a}, b={self.b}, c={self.c}, n={self.n})"
    
    def __eq__(self, other) -> bool:
        if not isinstance(other, Polynomial):
            return False
        return (self.a == other.a and self.b == other.b and 
                self.c == other.c and self.n == other.n)


class PolynomialSelector:
    """Handles polynomial selection for GNFS."""
    
    def __init__(self, n: int, m: int = None):
        self.n = n
        self.m = m or round(n ** (1/3))
        self.lp = 2 ** 16
        
    def select_polynomials(self, num: int = 10) -> List[Polynomial]:
        """Select multiple polynomials optimized for the given n."""
        polynomials = []
        for _ in range(num * 100):
            if len(polynomials) >= num:
                break
            poly = self._generate_polynomial()
            if poly is not None:
                polynomials.append(poly)
        return polynomials
    
    def _generate_polynomial(self) -> Optional[Polynomial]:
        """Generate a random polynomial."""
        a = random.randint(1, 100)
        c = self.n % a
        b_approx = int(math.sqrt(4 * a * c))
        b = random.randint(max(0, b_approx - 100), b_approx + 100)
        return Polynomial(a, b, c, self.n)
    
    def optimize_skewness(self, poly: Polynomial) -> Polynomial:
        """Optimize polynomial skewness for better sieving."""
        if poly.a <= 0:
            return poly
        c_new = int(round((poly.b * poly.b - poly.d) / (4 * poly.a)))
        return Polynomial(poly.a, poly.b, c_new, self.n)
    
    def murphy_e_score(self, poly: Polynomial, X: int = 10**6) -> float:
        """
        Compute Murphy E-score for polynomial quality.
        
        Higher scores indicate better polynomials for sieving.
        """
        alpha = self._compute_alpha(poly)
        z = 1.0
        for p in range(2, min(1000, X)):
            if is_prime(p):
                e_p = self._murphy_factor(p, poly)
                z *= (1 - e_p) / (1 - 1/p) ** 2
        return math.exp(alpha) * z
    
    def _compute_alpha(self, poly: Polynomial) -> float:
        """Compute alpha value for Murphy E-score."""
        alpha = 0.0
        for p in range(2, 1000):
            if is_prime(p):
                v = self._valuation_at_prime(p, poly)
                if v > 0:
                    alpha += math.log(p) * (v - 1) / p
        return alpha
    
    def _valuation_at_prime(self, p: int, poly: Polynomial) -> int:
        """Compute p-adic valuation at prime p."""
        a, b, c = poly.a % p, poly.b % p, poly.c % p
        if a == 0:
            return 0
        disc = (b * b - 4 * a * c) % p
        if disc == 0:
            return 1
        legendre = pow(disc, (p-1)//2, p)
        if legendre == p - 1:
            return 0
        return 2
    
    def _murphy_factor(self, p: int, poly: Polynomial) -> float:
        """Compute Murphy factor for prime p."""
        a, b, c = poly.a, poly.b, poly.c
        roots: List[int] = []
        
        if a % p == 0:
            if b % p == 0:
                roots = [0]
        else:
            try:
                inv_2a = pow(2*a, -1, p)
            except ValueError:
                return 0.0
            
            disc = b*b - 4*a*c
            disc_mod = disc % p
            sqrt_disc = mod_sqrt(disc_mod, p)
            if sqrt_disc is not None:
                r1 = (-b + sqrt_disc) * inv_2a % p
                r2 = (-b - sqrt_disc) * inv_2a % p
                roots = [r1, r2] if r1 != r2 else [r1]
        
        return len(roots) / p
