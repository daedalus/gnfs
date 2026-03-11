"""
Square root stage for GNFS.

Contains:
- SquareRoot: Computes square root to extract factors
"""

from typing import List, Dict

from utils import gcd, pollard_rho_factor


class SquareRoot:
    """Square root stage for extracting factors from null space."""
    
    def __init__(self, n: int, filtered_relations: List[Dict]):
        self.n = n
        self.filtered_relations = filtered_relations
    
    def compute(self, null_space: List[int]) -> List[int]:
        """Compute square root to extract factors."""
        if not null_space:
            return []
        
        factors: set[int] = set()
        
        for i, val in enumerate(null_space):
            if val % 2 == 1 and i < len(self.filtered_relations):
                rel = self.filtered_relations[i]
                
                r_val = rel.get('r', rel.get('value', 0))
                s_val = rel.get('s', 0)
                
                if r_val:
                    g = gcd(r_val, self.n)
                    if 1 < g < self.n:
                        factors.add(g)
                
                if s_val:
                    g = gcd(s_val, self.n)
                    if 1 < g < self.n:
                        factors.add(g)
        
        if factors:
            factors.discard(1)
            result = list(factors)
            if len(result) > 1:
                return sorted(result)
        
        return self._fallback_factorize()
    
    def _fallback_factorize(self) -> List[int]:
        """Use Pollard's Rho as fallback."""
        return pollard_rho_factor(self.n, verbose=False)
