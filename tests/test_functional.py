"""
Functional tests for GNFS implementation.

These tests verify that the GNFS factorization algorithm correctly
factors various numbers and produces valid results.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnfs import gnfs_factor, verify_factorization


TEST_CASES = [
    (4, [2, 2]),
    (6, [2, 3]),
    (15, [3, 5]),
    (21, [3, 7]),
    (35, [5, 7]),
    (77, [7, 11]),
    (100, [2, 2, 5, 5]),
    (256, [2, 2, 2, 2, 2, 2, 2, 2]),
    (143, [11, 13]),
    (437, [19, 23]),
]


def run_functional_tests(verbose: bool = True) -> dict:
    """
    Run functional tests for GNFS implementation.
    
    Args:
        verbose: Print progress and results
        
    Returns:
        Dictionary with test results:
        {
            'tests': List of test results,
            'passed': Number of passed tests,
            'failed': Number of failed tests
        }
    """
    results = {
        'tests': [],
        'passed': 0,
        'failed': 0
    }
    
    if verbose:
        print("Running functional tests...")
    
    for n, expected in TEST_CASES:
        result = {
            'input': n,
            'expected': expected,
            'output': None,
            'success': False,
            'error': None
        }
        
        try:
            factors, _ = gnfs_factor(n, verbose=False)
            factors_sorted = sorted(factors)
            result['output'] = factors_sorted
            
            if factors_sorted == expected:
                result['success'] = True
                results['passed'] += 1
                status = "✓"
            else:
                results['failed'] += 1
                status = "✗"
            
            if verbose:
                print(f"  {status} n={n}: expected={expected}, got={factors_sorted}")
                
        except Exception as e:
            result['error'] = str(e)
            results['failed'] += 1
            if verbose:
                print(f"  ✗ n={n}: ERROR - {e}")
        
        results['tests'].append(result)
    
    if verbose:
        print(f"\nResults: {results['passed']}/{results['passed'] + results['failed']} passed")
    
    return results


def main():
    """Run functional tests as standalone script."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run GNFS functional tests')
    parser.add_argument('-q', '--quiet', action='store_true', 
                       help='Quiet mode (less verbose output)')
    args = parser.parse_args()
    
    results = run_functional_tests(verbose=not args.quiet)
    
    sys.exit(0 if results['passed'] == len(TEST_CASES) else 1)


if __name__ == '__main__':
    main()
