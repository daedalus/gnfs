"""
Unit tests for GNFS implementation.
"""

import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnfs import gnfs_factor
from utils import (
    is_prime, gcd, pollard_rho_factor,
    generate_prime, generate_semiprime, is_semiprime,
    verify_factorization
)
from polynomial import Polynomial, PolynomialSelector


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
