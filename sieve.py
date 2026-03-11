"""
Sieve implementation for GNFS.

Contains:
- QuadraticSieve: Collects relations by sieving
"""

import math
import time
from typing import List, Dict, Tuple, Optional

from utils import Metrics
from polynomial import Polynomial


class QuadraticSieve:
    """Quadratic Sieve implementation for collecting relations."""
    
    def __init__(self, n: int, factor_base: List[int], 
                 poly: Polynomial, metrics: Metrics):
        self.n = n
        self.factor_base = factor_base
        self.poly = poly
        self.metrics = metrics
        self.relations: List[Dict] = []
        
    def sieve(self, X: int = 100000) -> List[Dict]:
        """
        Perform quadratic sieving to find smooth relations.
        
        Uses the quadratic polynomial Q(x) = (ax + b)^2 - n
        and finds values where Q(x) factors completely over factor base.
        """
        self.metrics.log("Starting quadratic sieve...", 2)
        start = time.time()
        
        m = int(math.sqrt(self.n))
        a = self.poly.a
        b = self.poly.b
        c = self.poly.c
        
        fb_max = self.factor_base[-1] if self.factor_base else 0
        
        sieve_array = [0.0] * (2 * X + 1)
        log_p = {p: math.log(p) for p in self.factor_base}
        
        for p in self.factor_base:
            if p == 2:
                continue
            
            r = 0
            for r in range(p):
                if (a * r * r + b * r + c) % p == 0:
                    break
            
            for x in range(r - X % p, X, p):
                idx = x + X
                sieve_array[idx] += log_p[p]
        
        smooth_count = 0
        partial_count = 0
        
        for x in range(-X, X + 1):
            if smooth_count >= X // 10:
                break
                
            val = a * x * x + b * x + c
            
            if abs(val) < 2:
                continue
            
            log_val = math.log(abs(val))
            
            if sieve_array[x + X] > 0.9 * log_val:
                factors = self._trial_divide(abs(val))
                
                if factors is not None:
                    full_smooth = all(p[0] in self.factor_base for p in factors)
                    
                    if full_smooth:
                        self.relations.append({
                            'a': a, 'b': b, 'c': c,
                            'x': x,
                            'value': val,
                            'factors': factors,
                            'smooth': True
                        })
                        smooth_count += 1
                        self.metrics.smooth_relations += 1
                    elif len(factors) > 0:
                        remaining = abs(val)
                        for p, e in factors:
                            while remaining % p == 0:
                                remaining //= p
                        
                        if remaining < fb_max * fb_max:
                            self.relations.append({
                                'a': a, 'b': b, 'c': c,
                                'x': x,
                                'value': val,
                                'factors': factors,
                                'smooth': False
                            })
                            partial_count += 1
                            self.metrics.partial_relations += 1
        
        self.metrics.total_relations = len(self.relations)
        self.metrics.log(f"Sieved in {time.time() - start:.2f}s: "
                        f"{smooth_count} smooth, {partial_count} partial", 2)
        
        return self.relations
    
    def _trial_divide(self, n: int) -> Optional[List[Tuple[int, int]]]:
        """Trial divide n by factor base primes."""
        if n == 0:
            return None
            
        factors = []
        temp = n
        
        for p in self.factor_base:
            if p * p > temp:
                break
            if temp % p == 0:
                exp = 0
                while temp % p == 0:
                    temp //= p
                    exp += 1
                factors.append((p, exp))
        
        return factors if temp == 1 else None
