"""
Unit tests for GNFS implementation.
"""

import unittest
import sys
import os
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnfs import gnfs_factor, GNFS
from utils import (
    is_prime, gcd, pollard_rho_factor,
    generate_prime, generate_semiprime, is_semiprime,
    verify_factorization, Metrics, mod_sqrt,
    save_relations_to_cache, load_relations_from_cache,
    clear_cache, get_cache_path
)
from polynomial import Polynomial, PolynomialSelector
from linalg import LinearAlgebra
from filter import Filter
from sieve import QuadraticSieve
from sqrt import SquareRoot


class TestBasicOperations(unittest.TestCase):
    """Test basic arithmetic operations."""
    
    def test_gcd(self):
        self.assertEqual(gcd(48, 18), 6)
        self.assertEqual(gcd(17, 13), 1)
        self.assertEqual(gcd(100, 25), 25)
        self.assertEqual(gcd(0, 5), 5)
        self.assertEqual(gcd(5, 0), 5)
    
    def test_is_prime(self):
        self.assertFalse(is_prime(1))
        self.assertTrue(is_prime(2))
        self.assertTrue(is_prime(3))
        self.assertFalse(is_prime(4))
        self.assertTrue(is_prime(5))
        self.assertFalse(is_prime(6))
        self.assertTrue(is_prime(7))
        self.assertFalse(is_prime(8))
        self.assertFalse(is_prime(9))
        self.assertFalse(is_prime(10))
        
        self.assertTrue(is_prime(17))
        self.assertTrue(is_prime(97))
        self.assertTrue(is_prime(541))
        
        self.assertFalse(is_prime(100))
        self.assertFalse(is_prime(256))
        self.assertFalse(is_prime(1000))
    
    def test_mod_sqrt_p4(self):
        result = mod_sqrt(4, 5)
        self.assertIsNotNone(result)
        self.assertEqual((result * result) % 5, 4)
    
    def test_mod_sqrt_p8(self):
        result = mod_sqrt(16, 17)
        self.assertIsNotNone(result)
        self.assertEqual((result * result) % 17, 16)
    
    def test_mod_sqrt_zero(self):
        self.assertEqual(mod_sqrt(0, 13), 0)
    
    def test_mod_sqrt_p2(self):
        self.assertEqual(mod_sqrt(1, 2), 1)


class TestFactorization(unittest.TestCase):
    """Test factorization algorithms."""
    
    def test_pollard_rho_small(self):
        self.assertEqual(sorted(pollard_rho_factor(4)), [2, 2])
        self.assertEqual(sorted(pollard_rho_factor(6)), [2, 3])
        self.assertEqual(sorted(pollard_rho_factor(15)), [3, 5])
        self.assertEqual(sorted(pollard_rho_factor(21)), [3, 7])
    
    def test_pollard_rho_medium(self):
        self.assertEqual(sorted(pollard_rho_factor(77)), [7, 11])
        self.assertEqual(sorted(pollard_rho_factor(143)), [11, 13])
        self.assertEqual(sorted(pollard_rho_factor(437)), [19, 23])
    
    def test_gnfs_small(self):
        factors, _ = gnfs_factor(4, verbose=False)
        self.assertEqual(sorted(factors), [2, 2])
        factors, _ = gnfs_factor(6, verbose=False)
        self.assertEqual(sorted(factors), [2, 3])
        factors, _ = gnfs_factor(15, verbose=False)
        self.assertEqual(sorted(factors), [3, 5])
    
    def test_gnfs_medium(self):
        result, _ = gnfs_factor(143, verbose=False)
        self.assertTrue(verify_factorization(143, result))
        
        result, _ = gnfs_factor(437, verbose=False)
        self.assertTrue(verify_factorization(437, result))
        
        result, _ = gnfs_factor(1001, verbose=False)
        self.assertTrue(verify_factorization(1001, result))
    
    def test_perfect_squares(self):
        result, _ = gnfs_factor(100, verbose=False)
        self.assertTrue(verify_factorization(100, result))
        
        result, _ = gnfs_factor(256, verbose=False)
        self.assertTrue(verify_factorization(256, result))


class TestPrimeGeneration(unittest.TestCase):
    """Test prime and semiprime generation."""
    
    def test_generate_prime(self):
        p = generate_prime(16)
        self.assertTrue(is_prime(p))
        self.assertGreaterEqual(p, 2**15)
        self.assertLess(p, 2**16)
    
    def test_generate_semiprime(self):
        n = generate_semiprime(20)
        self.assertTrue(is_semiprime(n))
        
    def test_semiprime_check(self):
        self.assertTrue(is_semiprime(15))
        self.assertTrue(is_semiprime(21))
        self.assertTrue(is_semiprime(77))
        self.assertFalse(is_semiprime(12))
        self.assertFalse(is_semiprime(7))
        self.assertFalse(is_semiprime(1))


class TestPolynomial(unittest.TestCase):
    """Test polynomial selection and properties."""
    
    def test_polynomial_creation(self):
        poly = Polynomial(1, 2, 3, 100)
        self.assertEqual(poly.a, 1)
        self.assertEqual(poly.b, 2)
        self.assertEqual(poly.c, 3)
        self.assertEqual(poly.n, 100)
    
    def test_polynomial_evaluation(self):
        poly = Polynomial(1, 2, 3, 100)
        
        self.assertEqual(poly.evaluate_rational(5), -51)
        self.assertEqual(poly.evaluate_algebraic(5), 38)
    
    def test_polynomial_skewness(self):
        poly = Polynomial(1, 2, 3, 100)
        self.assertAlmostEqual(poly.skewness, 1.0, places=2)
        
        poly2 = Polynomial(8, 2, 3, 100)
        self.assertAlmostEqual(poly2.skewness, 2.0, places=2)
    
    def test_polynomial_selector(self):
        selector = PolynomialSelector(1000)
        polynomials = selector.select_polynomials(5)
        self.assertLessEqual(len(polynomials), 5)
        
        for poly in polynomials:
            self.assertEqual(poly.n, 1000)
    
    def test_murphy_e_score(self):
        selector = PolynomialSelector(1000)
        polynomials = selector.select_polynomials(1)
        
        if polynomials:
            score = selector.murphy_e_score(polynomials[0])
            self.assertGreater(score, 0)
    
    def test_generate_polynomial(self):
        selector = PolynomialSelector(1000)
        poly = selector._generate_polynomial()
        
        self.assertIsNotNone(poly)
        self.assertEqual(poly.n, 1000)
        self.assertGreater(poly.a, 0)
    
    def test_optimize_skewness(self):
        poly = Polynomial(4, 5, 6, 1000)
        selector = PolynomialSelector(1000)
        
        optimized = selector.optimize_skewness(poly)
        
        self.assertEqual(optimized.n, 1000)
        self.assertGreater(optimized.a, 0)
    
    def test_valuation_at_prime(self):
        selector = PolynomialSelector(1000)
        poly = Polynomial(1, 2, 3, 1000)
        
        val = selector._valuation_at_prime(2, poly)
        self.assertIsInstance(val, int)
        self.assertGreaterEqual(val, 0)


class TestVerification(unittest.TestCase):
    """Test factorization verification."""
    
    def test_verify_factorization(self):
        self.assertTrue(verify_factorization(15, [3, 5]))
        self.assertTrue(verify_factorization(100, [2, 2, 5, 5]))
        self.assertTrue(verify_factorization(143, [11, 13]))
        
        self.assertFalse(verify_factorization(15, [3, 3]))
        self.assertFalse(verify_factorization(15, [5, 5]))


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error handling."""
    
    def test_factor_one(self):
        factors, _ = gnfs_factor(1, verbose=False)
        self.assertEqual(factors, [])
    
    def test_factor_negative(self):
        result, _ = gnfs_factor(-15, verbose=False)
        self.assertEqual(result[0], -1)
        self.assertEqual(sorted(result[1:]), [3, 5])
    
    def test_factor_prime(self):
        result, _ = gnfs_factor(17, verbose=False)
        self.assertEqual(result, [17])
        
        result, _ = gnfs_factor(541, verbose=False)
        self.assertEqual(result, [541])


class TestRegression(unittest.TestCase):
    """Regression tests for known issues."""
    
    def test_previously_failing_cases(self):
        test_cases = [
            4, 6, 8, 9, 10, 12, 14, 15, 16, 18, 20,
            21, 22, 24, 25, 26, 27, 28, 30, 33, 34,
            35, 36, 38, 39, 40, 42, 44, 45, 46, 48,
            49, 50, 51, 52, 54, 55, 56, 57, 58, 60,
        ]
        
        for n in test_cases:
            result, _ = gnfs_factor(n, verbose=False)
            self.assertTrue(
                verify_factorization(n, result),
                f"Failed to factor {n}: got {result}"
            )


class TestLinearAlgebra(unittest.TestCase):
    """Test linear algebra operations."""
    
    def test_matrix_vector_multiplication(self):
        mat = [
            [1, 0, 1],
            [1, 1, 0],
            [0, 1, 1]
        ]
        vec = [1, 0, 1]
        result = LinearAlgebra.mat_vec_mul(mat, vec)
        self.assertEqual(result, [0, 1, 1])
    
    def test_matrix_multiplication(self):
        A = [
            [1, 0, 1],
            [1, 1, 0]
        ]
        B = [
            [1, 1],
            [0, 1],
            [1, 0]
        ]
        result = LinearAlgebra.mat_mat_mul(A, B)
        self.assertEqual(result[0], [0, 1])
        self.assertEqual(result[1], [1, 0])
    
    def test_gaussian_elimination(self):
        matrix = [
            [1, 0, 1, 0],
            [1, 1, 0, 1],
            [0, 1, 1, 1]
        ]
        la = LinearAlgebra(matrix)
        result = la.gaussian_elimination(matrix)
        self.assertTrue(len(result) > 0)
    
    def test_null_space_small(self):
        matrix = [
            [1, 1, 1],
            [1, 1, 0],
            [0, 1, 1]
        ]
        la = LinearAlgebra(matrix)
        null_space = la.find_null_space(matrix)
        if null_space:
            result = LinearAlgebra.mat_vec_mul(matrix, null_space)
            self.assertTrue(all(v == 0 for v in result))
    
    def test_block_lanczos(self):
        matrix = [
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 1]
        ]
        la = LinearAlgebra(matrix)
        result = la.block_lanczos(matrix, block_size=4)
        if result:
            check = LinearAlgebra.mat_vec_mul(matrix, result)
            self.assertTrue(all(v == 0 for v in check) or len(check) == 0)
    
    def test_solve_method(self):
        matrix = [
            [1, 1, 1, 0],
            [1, 1, 0, 1],
            [0, 1, 1, 1],
            [1, 0, 1, 1]
        ]
        la = LinearAlgebra(matrix)
        result = la.solve()
        
        if result:
            check = LinearAlgebra.mat_vec_mul(matrix, result)
            self.assertTrue(all(v == 0 for v in check) or len(check) == 0)


class TestFilter(unittest.TestCase):
    """Test filtering and matrix building."""
    
    def test_filter_basic(self):
        relations = [
            {
                'a': 1, 'b': 1,
                'r': 6, 's': 6,
                'r_factors': {2: 1, 3: 1},
                's_factors': {2: 1, 3: 1}
            }
        ]
        factor_base = [2, 3, 5]
        
        f = Filter(relations, factor_base)
        filtered = f.filter()
        self.assertIsInstance(filtered, list)
    
    def test_build_matrix(self):
        relations = [
            {
                'a': 1, 'b': 1,
                'r': 4, 's': 4,
                'r_factors': {2: 2},
                's_factors': {2: 2}
            },
            {
                'a': 1, 'b': 2,
                'r': 9, 's': 9,
                'r_factors': {3: 2},
                's_factors': {3: 2}
            }
        ]
        factor_base = [2, 3]
        
        f = Filter(relations, factor_base)
        f.filtered_relations = relations
        matrix = f.build_matrix()
        
        self.assertEqual(len(matrix), 2)
        self.assertEqual(len(matrix[0]), 2)
    
    def test_count_primes(self):
        relations = [
            {
                'r_factors': {2: 1, 3: 1},
                's_factors': {2: 1, 3: 1}
            }
        ]
        factor_base = [2, 3, 5]
        
        f = Filter(relations, factor_base)
        counts = f._count_primes()
        
        self.assertEqual(counts[2], 2)
        self.assertEqual(counts[3], 2)
    
    def test_is_valid_relation(self):
        relations = [
            {
                'r_factors': {2: 1},
                's_factors': {2: 1}
            }
        ]
        factor_base = [2, 3]
        
        f = Filter(relations, factor_base, min_prime_count=1)
        counts = {2: 2, 3: 1}
        
        valid = f._is_valid_relation(relations[0], counts)
        self.assertTrue(valid)


class TestQuadraticSieve(unittest.TestCase):
    """Test quadratic sieve sieving."""
    
    def test_sieve_creation(self):
        n = 10007
        factor_base = [2, 3, 5, 7, 11]
        poly = Polynomial(1, 3, 2, n)
        metrics = Metrics(verbose=False)
        
        qs = QuadraticSieve(n, factor_base, poly, metrics)
        self.assertEqual(qs.n, n)
        self.assertEqual(len(qs.factor_base), 5)
    
    def test_trial_divide(self):
        n = 10007
        factor_base = [2, 3, 5, 7, 11]
        poly = Polynomial(1, 3, 2, n)
        metrics = Metrics(verbose=False)
        
        qs = QuadraticSieve(n, factor_base, poly, metrics)
        
        factors = qs._trial_divide(4)
        
        self.assertIsNotNone(factors)
        self.assertEqual(factors, [(2, 2)])
    
    def test_trial_divide_not_smooth(self):
        n = 10007
        factor_base = [2, 3, 5, 7, 11]
        poly = Polynomial(1, 3, 2, n)
        metrics = Metrics(verbose=False)
        
        qs = QuadraticSieve(n, factor_base, poly, metrics)
        factors = qs._trial_divide(14)
        
        self.assertIsNone(factors)
    
    def test_sieve_small(self):
        n = 10007
        factor_base = [2, 3, 5, 7, 11]
        poly = Polynomial(1, 3, 2, n)
        metrics = Metrics(verbose=False)
        
        qs = QuadraticSieve(n, factor_base, poly, metrics)
        relations = qs.sieve(X=100)
        
        self.assertIsInstance(relations, list)


class TestSquareRoot(unittest.TestCase):
    """Test square root stage for factor extraction."""
    
    def test_square_root_creation(self):
        sr = SquareRoot(100, [])
        self.assertEqual(sr.n, 100)
    
    def test_square_root_empty_relations(self):
        sr = SquareRoot(100, [])
        result = sr.compute([])
        self.assertIsInstance(result, list)
    
    def test_square_root_fallback(self):
        sr = SquareRoot(77, [])
        result = sr._fallback_factorize()
        self.assertTrue(len(result) >= 2)


class TestMetrics(unittest.TestCase):
    """Test metrics collection."""
    
    def test_metrics_creation(self):
        m = Metrics(verbose=False)
        self.assertIsNotNone(m)
    
    def test_metrics_timing(self):
        m = Metrics(verbose=False)
        m.start_stage("test_stage")
        import time
        time.sleep(0.01)
        m.end_stage()
        
        self.assertIn("test_stage", m.stage_times)
        self.assertGreater(m.stage_times["test_stage"], 0)
    
    def test_metrics_logging(self):
        m = Metrics(verbose=False, log_level=3)
        m.log("test message", 3)
        
    def test_metrics_summary(self):
        m = Metrics(verbose=False)
        m.factor_base_size = 100
        m.total_relations = 5000
        m.smooth_relations = 4000
        m.partial_relations = 500
        m.filtered_relations = 3500
        m.matrix_rows = 3500
        m.matrix_cols = 100
        m.linalg_iterations = 50
        
        m.print_summary()


class TestCache(unittest.TestCase):
    """Test caching functions."""
    
    def test_get_cache_path(self):
        path = get_cache_path(12345)
        self.assertIsNotNone(path)
        self.assertIn('12345', path)
    
    def test_save_and_load_relations(self):
        relations = [{'a': 1, 'b': 2, 'factors': [2, 3]}]
        factor_base = [2, 3, 5]
        polynomial = {'a': 1, 'b': 2, 'c': 3}
        
        save_relations_to_cache(99999, relations, factor_base, polynomial)
        
        cached = load_relations_from_cache(99999)
        
        self.assertIsNotNone(cached)
        self.assertEqual(cached['n'], 99999)
        self.assertEqual(len(cached['relations']), 1)
        self.assertEqual(cached['factor_base'], factor_base)
        
        clear_cache(99999)
    
    def test_load_nonexistent_cache(self):
        cached = load_relations_from_cache(999999999)
        self.assertIsNone(cached)
    
    def test_clear_cache(self):
        save_relations_to_cache(88888, [], [])
        clear_cache(88888)
        cached = load_relations_from_cache(88888)
        self.assertIsNone(cached)


class TestGNFSClass(unittest.TestCase):
    """Test GNFS class directly."""
    
    def test_gnfs_initialization(self):
        gnfs = GNFS(10007, verbose=False)
        self.assertEqual(gnfs.n, 10007)
        self.assertFalse(gnfs.verbose)
    
    def test_extract_small_factors(self):
        gnfs = GNFS(12, verbose=False)
        factors = gnfs._extract_small_factors()
        self.assertIsNotNone(factors)
        self.assertEqual(sorted(factors), [2, 2, 3])
    
    def test_select_polynomial(self):
        gnfs = GNFS(10007, verbose=False)
        poly = gnfs._select_polynomial()
        self.assertIsNotNone(poly)
        self.assertEqual(poly.n, 10007)
    
    def test_generate_factor_base(self):
        gnfs = GNFS(10007, verbose=False)
        gnfs._generate_factor_base()
        self.assertGreater(len(gnfs.factor_base), 0)
        self.assertTrue(all(is_prime(p) for p in gnfs.factor_base))
    
    def test_factor_smooth(self):
        gnfs = GNFS(10007, verbose=False)
        gnfs._generate_factor_base()
        result = gnfs._factor_smooth(4)
        self.assertIsNotNone(result)
        self.assertIn(2, result)
    
    def test_try_relation(self):
        gnfs = GNFS(10007, verbose=False)
        gnfs._select_polynomial()
        gnfs._generate_factor_base()
        gnfs._try_relation(1, 1)


def run_tests():
    """Run all unit tests and return results."""
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return {
        'tests': result.testsRun,
        'failures': len(result.failures),
        'errors': len(result.errors),
        'success': result.wasSuccessful()
    }


if __name__ == '__main__':
    run_tests()
