"""
Benchmark tests for GNFS implementation.

These tests measure factorization performance on semiprimes
of increasing bit sizes.
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnfs import gnfs_factor, generate_semiprime, verify_factorization


DEFAULT_BITSIZES = [10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 96]


def run_bitsize_tests(bits_list: list = None, verbose: bool = True, 
                       max_time_per_test: float = 60.0) -> dict:
    """
    Run factorization tests on semiprimes of increasing bit sizes.
    
    Args:
        bits_list: List of bit sizes to test (default: 10-96 bits)
        verbose: Print progress information
        max_time_per_test: Maximum time in seconds per test (None for unlimited)
        
    Returns:
        Dictionary with test results:
        {
            'tests': List of test results,
            'passed': Number of passed tests,
            'failed': Number of failed tests
        }
    """
    if bits_list is None:
        bits_list = DEFAULT_BITSIZES
    
    results = {
        'tests': [],
        'passed': 0,
        'failed': 0
    }
    
    if verbose:
        print(f"Running bitsize benchmark tests (max {max_time_per_test}s per test)...")
    
    for bits in bits_list:
        test_result = {
            'bits': bits,
            'number': None,
            'factors': None,
            'time': None,
            'success': False,
            'error': None,
            'metrics': None
        }
        
        try:
            n = generate_semiprime(bits)
            test_result['number'] = n
            
            start = time.time()
            
            if max_time_per_test is not None:
                import signal
                
                def timeout_handler(signum, frame):
                    raise TimeoutError(f"Test exceeded {max_time_per_test}s")
                
                old_handler = signal.signal(signal.SIGALRM, timeout_handler)
                signal.alarm(int(max_time_per_test))
            
            factors, metrics = gnfs_factor(n, verbose=verbose, log_level=1)
            
            if max_time_per_test is not None:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)
            
            elapsed = time.time() - start
            
            test_result['time'] = elapsed
            test_result['factors'] = factors
            test_result['metrics'] = metrics.get_summary() if metrics else None
            
            if verify_factorization(n, factors):
                test_result['success'] = True
                results['passed'] += 1
                status = "✓"
            else:
                results['failed'] += 1
                status = "✗"
            
            if verbose:
                print(f"  {status} {bits} bits: {elapsed:.3f}s - factors={factors}")
                
        except TimeoutError as e:
            test_result['error'] = str(e)
            results['failed'] += 1
            if verbose:
                print(f"  ⊘ {bits} bits: TIMEOUT - {e}")
        except Exception as e:
            test_result['error'] = str(e)
            results['failed'] += 1
            if verbose:
                print(f"  ✗ {bits} bits: ERROR - {e}")
        
        results['tests'].append(test_result)
    
    if verbose:
        print(f"\nResults: {results['passed']}/{results['passed'] + results['failed']} passed")
    
    return results


def main():
    """Run benchmark tests as standalone script."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run GNFS benchmark tests')
    parser.add_argument('-q', '--quiet', action='store_true', 
                       help='Quiet mode (less verbose output)')
    parser.add_argument('-b', '--bits', type=int, nargs='+',
                       help='Bit sizes to test (default: 10 15 20 25 30 35 40)')
    parser.add_argument('-t', '--timeout', type=float, default=60.0,
                       help='Maximum time per test in seconds (default: 60)')
    args = parser.parse_args()
    
    bits = args.bits if args.bits else [10, 15, 20, 25, 30, 35, 40]
    results = run_bitsize_tests(bits_list=bits, verbose=not args.quiet, 
                                 max_time_per_test=args.timeout)
    
    sys.exit(0 if results['passed'] == len(bits) else 1)


if __name__ == '__main__':
    main()
