"""
Utility functions for GNFS implementation.

Contains:
- Primality testing (Miller-Rabin, gmpy2)
- GCD computation
- Modular arithmetic
- Prime/semiprime generation
- Pollard's Rho factorization
"""

import math
import random
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass, field

try:
    import gmpy2
    GMPY2_AVAILABLE = True
except ImportError:
    GMPY2_AVAILABLE = False


def is_prime(n: int) -> bool:
    """Check if n is prime using Miller-Rabin or gmpy2."""
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    
    if GMPY2_AVAILABLE:
        return gmpy2.is_prime(n)
    
    return _miller_rabin(n)


def _miller_rabin(n: int, k: int = 40) -> bool:
    """Miller-Rabin primality test."""
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    
    r, d = 0, n - 1
    while d % 2 == 0:
        r += 1
        d //= 2
    
    for _ in range(k):
        a = random.randrange(2, n - 1)
        x = pow(a, d, n)
        
        if x == 1 or x == n - 1:
            continue
        
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    
    return True


def gcd(a: int, b: int) -> int:
    """Compute greatest common divisor using Euclidean algorithm."""
    while b:
        a, b = b, a % b
    return abs(a)


def mod_sqrt(n: int, p: int) -> Optional[int]:
    """Compute modular square root using Tonelli-Shanks algorithm."""
    if n == 0:
        return 0
    if p == 2:
        return n
    
    if p % 4 == 3:
        return pow(n, (p + 1) // 4, p)
    
    if p % 8 == 5:
        v = pow(2, (p - 1) // 4, p)
        i = pow(n, (p - 1) // 2, p)
        x = (n * v * v) % p
        if i == 1:
            return (n * v) % p
        if i == p - 1:
            return (p - (n * v) % p) % p
        return None
    
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z = random.randrange(2, p)
    
    c = pow(z, q, p)
    x = pow(n, (q + 1) // 2, p)
    t = pow(n, q, p)
    m = s
    
    while t != 1:
        for i in range(1, m):
            if pow(t, 2 ** i, p) == 1:
                b = pow(c, 2 ** (m - i - 1), p)
                x = (x * b) % p
                t = (t * b * b) % p
                c = (b * b) % p
                m = i
                break
        else:
            return None
    
    return x


def generate_prime(bits: int) -> int:
    """Generate a random prime with specified bit length."""
    while True:
        n = random.getrandbits(bits)
        n |= (1 << (bits - 1)) | 1
        if is_prime(n):
            return n


def generate_semiprime(bits: int) -> int:
    """Generate a semiprime (product of two primes) with specified bit length."""
    half_bits = bits // 2
    p = generate_prime(half_bits)
    q = generate_prime(bits - half_bits)
    return p * q


def is_semiprime(n: int) -> bool:
    """Check if n is a semiprime (product of exactly two primes)."""
    if n < 4:
        return False
    
    factors = pollard_rho_factor(n, verbose=False)
    return len(factors) == 2 and factors[0] * factors[1] == n


def verify_factorization(n: int, factors: List[int]) -> bool:
    """Verify that factors multiply to n."""
    return math.prod(factors) == n


def pollard_rho_factor(n: int, verbose: bool = False) -> List[int]:
    """Factor n using Pollard's Rho algorithm (fully iterative)."""
    if n == 1:
        return []
    if is_prime(n):
        return [n]
    
    if n % 2 == 0:
        result = [2]
        remaining = n // 2
        if remaining > 1:
            result.extend(pollard_rho_factor(remaining, verbose))
        return result
    
    def f(x: int, m: int) -> int:
        return (x * x + 1) % m
    
    factors: List[int] = []
    to_factor = [n]
    max_attempts = 1000
    
    while to_factor:
        current = to_factor.pop()
        
        if current == 1:
            continue
            
        if is_prime(current):
            factors.append(current)
            continue
        
        if current % 2 == 0:
            factors.append(2)
            if current // 2 > 1:
                to_factor.append(current // 2)
            continue
        
        x = random.randrange(2, current)
        y = x
        d = 1
        attempts = 0
        
        while d == 1 and attempts < max_attempts:
            x = f(x, current)
            y = f(f(y, current), current)
            d = gcd(abs(x - y), current)
            attempts += 1
        
        if d == current:
            to_factor.append(current)
            for _ in range(5):
                x = random.randrange(2, current)
                y = x
                d = 1
                attempts = 0
                while d == 1 and attempts < max_attempts:
                    x = f(x, current)
                    y = f(f(y, current), current)
                    d = gcd(abs(x - y), current)
                    attempts += 1
                if d != current:
                    break
            
            if d == current:
                small_factors = _simple_factor(current)
                to_factor.extend(small_factors)
        else:
            to_factor.append(d)
            to_factor.append(current // d)
    
    return factors


def _simple_factor(n: int) -> List[int]:
    """Simple trial division for factoring when Pollard Rho fails."""
    factors = []
    for p in range(2, min(1000, int(math.sqrt(n)) + 1)):
        if n % p == 0:
            factors.append(p)
            n //= p
            while n % p == 0:
                factors.append(p)
                n //= p
    if n > 1:
        factors.append(n)
    return factors


@dataclass
class Metrics:
    """Track timing and statistics for GNFS factorization."""
    verbose: bool = True
    log_level: int = 1
    
    start_time: float = field(default_factory=lambda: __import__('time').time())
    stage_times: Dict[str, float] = field(default_factory=dict)
    stage_start: Optional[float] = None
    
    total_relations: int = 0
    filtered_relations: int = 0
    factor_base_size: int = 0
    matrix_rows: int = 0
    matrix_cols: int = 0
    linalg_iterations: int = 0
    smooth_relations: int = 0
    partial_relations: int = 0
    sieve_location: int = 0
    
    def start_stage(self, name: str):
        """Start timing a stage."""
        if self.stage_start is not None:
            self.end_stage()
        self.stage_start = __import__('time').time()
    
    def end_stage(self):
        """End timing the current stage."""
        if self.stage_start is not None:
            elapsed = __import__('time').time() - self.stage_start
            if self.stage_times:
                last_stage = list(self.stage_times.keys())[-1]
                self.stage_times[last_stage] = elapsed
            self.stage_start = None
    
    def log(self, msg: str, level: int = 1):
        """Log message based on verbosity level."""
        if self.verbose and level <= self.log_level:
            print(msg)
    
    def get_summary(self) -> Dict:
        """Get summary of all metrics."""
        total = __import__('time').time() - self.start_time
        return {
            'total_time': total,
            'stage_times': self.stage_times,
            'total_relations': self.total_relations,
            'filtered_relations': self.filtered_relations,
            'factor_base_size': self.factor_base_size,
            'matrix_size': f"{self.matrix_rows}x{self.matrix_cols}",
            'linalg_iterations': self.linalg_iterations,
            'smooth_relations': self.smooth_relations,
            'partial_relations': self.partial_relations,
        }
    
    def print_summary(self, detailed: bool = False):
        """Print metrics summary.
        
        Args:
            detailed: If True, print more detailed output
        """
        total = __import__('time').time() - self.start_time
        
        print("\n" + "="*50)
        print("GNFS METRICS SUMMARY")
        print("="*50)
        print(f"Total time: {total:.3f}s")
        
        if self.log_level >= 2 or detailed:
            print(f"Factor base size: {self.factor_base_size}")
            print(f"Total relations collected: {self.total_relations}")
            print(f"Smooth relations: {self.smooth_relations}")
            print(f"Partial relations: {self.partial_relations}")
            print(f"Filtered relations: {self.filtered_relations}")
        
        print(f"Matrix dimensions: {self.matrix_rows}x{self.matrix_cols}")
        print(f"Lanczos iterations: {self.linalg_iterations}")
        
        if self.log_level >= 3 or detailed:
            print("\nDetailed stage times:")
            for stage, t in self.stage_times.items():
                print(f"  {stage}: {t:.3f}s")
            print("\nAll stages:")
            for stage, t in self.stage_times.items():
                pct = (t / total * 100) if total > 0 else 0
                print(f"  {stage:30s}: {t:8.3f}s ({pct:5.1f}%)")
        else:
            print("\nStage times:")
            for stage, t in self.stage_times.items():
                print(f"  {stage}: {t:.3f}s")
        print("="*50)
