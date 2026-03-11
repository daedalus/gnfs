"""
GNFS - General Number Field Sieve Integer Factorization Tool

Main orchestrator module that coordinates all GNFS stages.

This module implements the General Number Field Sieve (GNFS) algorithm
for integer factorization by coordinating:
- Polynomial Selection (polynomial.py)
- Sieving (sieve.py)
- Filtering (filter.py)
- Linear Algebra (linalg.py)
- Square Root (sqrt.py)
"""

import math
import time
from typing import List, Dict, Optional, Tuple

from utils import (
    is_prime, pollard_rho_factor, Metrics, 
    generate_semiprime, verify_factorization
)
from polynomial import Polynomial, PolynomialSelector
from sieve import QuadraticSieve
from filter import Filter
from linalg import LinearAlgebra
from sqrt import SquareRoot


class GNFS:
    """
    General Number Field Sieve implementation.
    
    The GNFS algorithm works in stages:
    1. Polynomial Selection - find optimal polynomial (a, b, c)
    2. Sieving - collect relations (a, b) where both sides factor over factor base
    3. Filtering - build matrix from relations
    4. Linear Algebra - find null space to get congruences
    5. Square Root - compute square root to get factors
    """
    
    def __init__(self, n: int, verbose: bool = True, log_level: int = 1, 
                 use_fallback: bool = True, use_quadratic_sieve: bool = True):
        self.n = n
        self.verbose = verbose
        self.log_level = log_level
        self.use_fallback = use_fallback
        self.use_quadratic_sieve = use_quadratic_sieve
        self.metrics = Metrics(verbose=verbose, log_level=log_level)
        self.relations: List[Dict] = []
        self.filtered_relations: List[Dict] = []
        self.polynomial: Optional[Polynomial] = None
        self.factor_base: List[int] = []
        
    def factorize(self) -> List[int]:
        """Factor n using GNFS algorithm."""
        self.metrics.start_time = time.time()
        
        if is_prime(self.n):
            return [self.n]
        
        if self.n < 2:
            return []
        
        small_factors = self._extract_small_factors()
        if small_factors:
            return small_factors
        
        self.metrics.log(f"Starting GNFS factorization of {self.n}", 1)
        
        self.metrics.start_stage("polynomial_selection")
        self.polynomial = self._select_polynomial()
        
        # Log polynomial at level 2, detailed polynomial info at level 3
        self.metrics.log(f"Polynomial: a={self.polynomial.a}, b={self.polynomial.b}, "
                        f"c={self.polynomial.c}, skewness={self.polynomial.skewness:.2f}", 1)
        
        if self.metrics.log_level >= 3:
            self.metrics.log(f"  Polynomial: f(x) = {self.polynomial.a}x^2 + {self.polynomial.b}x + {self.polynomial.c}", 3)
            self.metrics.log(f"  Discriminant: d = {self.polynomial.d}", 3)
            self.metrics.log(f"  m = n/a = {self.polynomial.m}", 3)
            self.metrics.log(f"  f(m) = {self.polynomial.evaluate_algebraic(self.polynomial.m)}", 3)
        
        self.metrics.end_stage()
        
        self.metrics.start_stage("factor_base")
        self._generate_factor_base()
        self.metrics.factor_base_size = len(self.factor_base)
        self.metrics.log(f"Factor base size: {len(self.factor_base)}", 1)
        self.metrics.end_stage()
        
        self.metrics.start_stage("sieving")
        self.metrics.log("Sieving...", 1)
        self._sieve()
        self.metrics.end_stage()
        
        self.metrics.log(f"Collected {len(self.relations)} relations", 1)
        
        if len(self.relations) < len(self.factor_base):
            if self.use_fallback:
                self.metrics.log("Insufficient relations, trying fallback...", 1)
                return self._fallback_factorize()
            else:
                self.metrics.log("Insufficient relations, fallback disabled.", 1)
                return []
        
        self.metrics.start_stage("filtering")
        self.metrics.log("Filtering relations...", 1)
        self._filter()
        self.metrics.log(f"Filtered to {len(self.filtered_relations)} relations", 1)
        self.metrics.end_stage()
        
        self.metrics.start_stage("linear_algebra")
        self.metrics.log("Building matrix and solving...", 1)
        null_space = self._linear_algebra()
        self.metrics.end_stage()
        
        if not null_space:
            if self.use_fallback:
                self.metrics.log("No null space found, trying fallback...", 1)
                return self._fallback_factorize()
            else:
                self.metrics.log("No null space found, fallback disabled.", 1)
                return []
        
        self.metrics.start_stage("square_root")
        self.metrics.log("Computing square root...", 1)
        factors = self._square_root(null_space)
        self.metrics.end_stage()
        
        if self.verbose:
            self.metrics.print_summary()
        
        return factors
    
    def _extract_small_factors(self) -> Optional[List[int]]:
        """Extract small prime factors."""
        factors = []
        n = self.n
        for p in [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]:
            while n % p == 0:
                factors.append(p)
                n //= p
        if factors and n > 1:
            factors.extend(pollard_rho_factor(n, verbose=False))
            return sorted(factors)
        elif factors:
            return sorted(factors)
        return None
    
    def _select_polynomial(self) -> Polynomial:
        """Select optimal polynomial using polynomial selector."""
        selector = PolynomialSelector(self.n)
        polynomials = selector.select_polynomials(1)
        if polynomials:
            return polynomials[0]
        
        a = 1
        c = self.n % a
        b = int(math.sqrt(4*a*c))
        return Polynomial(a, b, c, self.n)
    
    def _generate_factor_base(self):
        """Generate factor base primes."""
        bound = int(10 * math.exp(0.5 * math.log(self.n) ** (1/3) * 
                                   math.log(math.log(self.n)) ** (2/3)))
        for p in range(2, bound):
            if is_prime(p):
                self.factor_base.append(p)
    
    def _sieve(self):
        """Perform sieving to collect relations."""
        X = int(10**5)
        
        if self.use_quadratic_sieve and self.polynomial:
            qs = QuadraticSieve(self.n, self.factor_base, self.polynomial, self.metrics)
            self.relations = qs.sieve(X)
            self.metrics.log(f"Quadratic sieve found {len(self.relations)} relations", 2)
        
        # Naive sieving
        naive_count = 0
        for a_val in range(1, min(X // 100, 1000) + 1):
            for b_val in range(-X, X + 1, 100):
                if self._try_relation(a_val, b_val):
                    naive_count += 1
        
        self.metrics.log(f"Naive sieving found {naive_count} additional relations", 2)
    
    def _try_relation(self, a: int, b: int) -> bool:
        """Try to create a relation at (a, b)."""
        if a == 0:
            return False
        
        poly = self.polynomial
        if poly is None:
            return False
        
        r = a * poly.m + b
        r = r * r - self.n
        if r == 0:
            return False
        
        s = poly.evaluate_algebraic(b)
        if s == 0:
            return False
        
        r_factors = self._factor_smooth(abs(r))
        s_factors = self._factor_smooth(abs(s))
        
        if r_factors is not None and s_factors is not None:
            self.relations.append({
                'a': a, 'b': b,
                'r': r, 's': s,
                'r_factors': r_factors,
                's_factors': s_factors
            })
            return True
        return False
    
    def _factor_smooth(self, n: int) -> Optional[Dict[int, int]]:
        """Try to factor n over the factor base."""
        if n == 0:
            return None
        factors = {}
        for p in self.factor_base:
            if p * p > n:
                break
            while n % p == 0:
                factors[p] = factors.get(p, 0) + 1
                n //= p
        if n > 1:
            if n < self.factor_base[-1] ** 2:
                return None
            if is_prime(n):
                return None
        return factors
    
    def _filter(self):
        """Filter relations to build usable matrix."""
        filter_obj = Filter(self.relations, self.factor_base)
        self.filtered_relations = filter_obj.filter()
        self.metrics.filtered_relations = len(self.filtered_relations)
    
    def _linear_algebra(self) -> List[int]:
        """Solve linear system using Lanczos algorithm."""
        if len(self.filtered_relations) < 10:
            return []
        
        num_relations = len(self.filtered_relations)
        num_primes = len(self.factor_base)
        
        self.metrics.matrix_rows = num_relations
        self.metrics.matrix_cols = num_primes
        
        filter_obj = Filter(self.filtered_relations, self.factor_base)
        filter_obj.filtered_relations = self.filtered_relations
        matrix = filter_obj.build_matrix()
        
        la = LinearAlgebra(matrix)
        null_space = la.solve()
        
        self.metrics.linalg_iterations = len(null_space)
        
        return null_space
    
    def _square_root(self, null_space: List[int]) -> List[int]:
        """Compute square root to extract factors."""
        sqrt_obj = SquareRoot(self.n, self.filtered_relations)
        return sqrt_obj.compute(null_space)
    
    def _fallback_factorize(self) -> List[int]:
        """Use Pollard's Rho as fallback."""
        return pollard_rho_factor(self.n, verbose=False)


def gnfs_factor(n: int, verbose: bool = True, log_level: int = 1, 
                use_fallback: bool = True, 
                use_quadratic_sieve: bool = True) -> Tuple[List[int], Optional[Metrics]]:
    """
    Factor integer n using GNFS algorithm.
    
    Args:
        n: Integer to factor
        verbose: Print progress information
        log_level: Verbosity level (1=normal, 2=detailed, 3=debug)
        use_fallback: Use Pollard's Rho as fallback if GNFS fails
        use_quadratic_sieve: Use quadratic sieve (vs naive sieving)
        
    Returns:
        Tuple of (list of prime factors, metrics object)
    """
    if n == 1:
        return [], None
    if n < 0:
        factors, m = gnfs_factor(-n, verbose, log_level, use_fallback, use_quadratic_sieve)
        return [-1] + factors if factors else [-1], m
    
    for p in [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]:
        if n % p == 0:
            result = [p]
            remaining = n // p
            if remaining > 1:
                result.extend(gnfs_factor(remaining, verbose, log_level, use_fallback, use_quadratic_sieve)[0])
            return result, None
    
    if is_prime(n):
        return [n], None
    
    if n < 10**15:
        if use_fallback:
            return pollard_rho_factor(n, verbose), None
        else:
            return [], None
    
    gnfs = GNFS(n, verbose, log_level, use_fallback, use_quadratic_sieve)
    factors = gnfs.factorize()
    return factors, gnfs.metrics


def main():
    """Main entry point for GNFS factorization tool."""
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(
        description='GNFS - General Number Field Sieve Integer Factorization',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python gnfs.py 123456789012345678901234567890
  python gnfs.py -v 123456789012345678901234567890
  python gnfs.py --test
  python gnfs.py --bench
  python gnfs.py --semiprime 40
  python gnfs.py -vv --semiprime 50
        '''
    )
    
    parser.add_argument('number', nargs='?', type=int, help='Number to factor')
    parser.add_argument('-v', '--verbose', action='count', default=0,
                       help='Increase verbosity (-v, -vv, -vvv)')
    parser.add_argument('--test', action='store_true',
                       help='Run functional tests')
    parser.add_argument('--unit-test', action='store_true',
                       help='Run unit tests')
    parser.add_argument('--bench', metavar='BITS', nargs='?', const=40, type=int,
                       help='Run bitsize benchmark (default: 40 bits)')
    parser.add_argument('--semiprime', metavar='BITS', type=int, 
                       help='Generate and factor BITS-bit semiprime')
    parser.add_argument('-q', '--quiet', action='store_true',
                       help='Quiet mode (no output)')
    parser.add_argument('--no-fallback', action='store_true',
                       help='Disable Pollard-Rho fallback')
    parser.add_argument('--no-quadratic-sieve', action='store_true',
                       help='Disable quadratic sieve (use naive sieving only)')
    
    args = parser.parse_args()
    
    log_level = args.verbose + 1  # 1=minimal, 2=normal, 3=detailed, 4=debug
    verbose = not args.quiet and args.verbose >= 0
    use_fallback = not args.no_fallback
    use_quadratic_sieve = not args.no_quadratic_sieve
    
    if args.test:
        from tests.test_functional import run_functional_tests
        print("Running functional tests...")
        results = run_functional_tests(verbose=verbose)
        print(f"\nResults: {results['passed']}/{results['passed'] + results['failed']} passed")
        for test in results['tests']:
            status = "✓" if test['success'] else "✗"
            print(f"  {status} n={test['input']}: expected={test['expected']}, got={test['output']}")
        return
    
    if args.unit_test:
        from tests.test_unit import run_tests
        print("Running unit tests...")
        results = run_tests()
        print(f"\nResults: {results['tests']} tests, {results['failures']} failures, {results['errors']} errors")
        return
    
    if args.bench:
        from tests.test_benchmark import run_bitsize_tests
        bits = args.bench if args.bench else 40
        bits_list = list(range(10, bits + 1, 5))
        print(f"Running bitsize benchmark tests (up to {bits} bits)...")
        results = run_bitsize_tests(bits_list=bits_list, verbose=verbose)
        print(f"\nResults: {results['passed']}/{results['passed'] + results['failed']} passed")
        return
    
    if args.semiprime:
        from utils import generate_semiprime
        bits = args.semiprime
        print(f"Generating {bits}-bit semiprime...")
        n = generate_semiprime(bits)
        if verbose:
            print(f"Number: {n}")
        print(f"Factoring...")
        factors, metrics = gnfs_factor(n, verbose=verbose, log_level=log_level, 
                                        use_fallback=use_fallback, 
                                        use_quadratic_sieve=use_quadratic_sieve)
        if verbose and metrics:
            metrics.print_summary()
        print(f"Factors: {factors}")
        return
    
    if args.number is None:
        parser.print_help()
        sys.exit(1)
    
    n = args.number
    print(f"Factoring: {n}")
    factors, metrics = gnfs_factor(n, verbose=verbose, log_level=log_level, 
                                    use_fallback=use_fallback, 
                                    use_quadratic_sieve=use_quadratic_sieve)
    
    if verbose and metrics:
        metrics.print_summary()
    
    print(f"Factors: {factors}")


if __name__ == "__main__":
    main()
