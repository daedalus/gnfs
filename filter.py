"""
Filtering logic for GNFS.

Contains:
- Filter: Filters relations to build usable matrix
"""

from typing import List, Dict


class Filter:
    """Filters relations to build usable matrix for linear algebra."""
    
    def __init__(self, relations: List[Dict], factor_base: List[int], 
                 min_prime_count: int = 2):
        self.relations = relations
        self.factor_base = factor_base
        self.min_prime_count = min_prime_count
        self.filtered_relations: List[Dict] = []
    
    def filter(self) -> List[Dict]:
        """Filter relations based on prime counts."""
        prime_counts = self._count_primes()
        
        for rel in self.relations:
            if self._is_valid_relation(rel, prime_counts):
                self.filtered_relations.append(rel)
        
        return self.filtered_relations
    
    def _count_primes(self) -> Dict[int, int]:
        """Count occurrences of each prime across all relations."""
        prime_counts: Dict[int, int] = {}
        
        for rel in self.relations:
            # Handle both 'factors' (quadratic sieve) and 'r_factors'/'s_factors' (naive)
            for p in rel.get('r_factors', {}):
                prime_counts[p] = prime_counts.get(p, 0) + 1
            for p in rel.get('s_factors', {}):
                prime_counts[p] = prime_counts.get(p, 0) + 1
            for p in rel.get('factors', []):
                if isinstance(p, tuple):
                    prime_counts[p[0]] = prime_counts.get(p[0], 0) + p[1]
                elif isinstance(p, int):
                    prime_counts[p] = prime_counts.get(p, 0) + 1
        
        return prime_counts
    
    def _is_valid_relation(self, rel: Dict, prime_counts: Dict[int, int]) -> bool:
        """Check if a relation meets the filtering criteria."""
        for p in rel.get('r_factors', {}):
            if prime_counts.get(p, 0) < self.min_prime_count:
                return False
        
        for p in rel.get('s_factors', {}):
            if prime_counts.get(p, 0) < self.min_prime_count:
                return False
        
        # Handle 'factors' from quadratic sieve
        for p in rel.get('factors', []):
            if isinstance(p, tuple):
                if prime_counts.get(p[0], 0) < self.min_prime_count:
                    return False
            elif isinstance(p, int):
                if prime_counts.get(p, 0) < self.min_prime_count:
                    return False
        
        return True
    
    def build_matrix(self) -> List[List[int]]:
        """Build sparse matrix from filtered relations."""
        if not self.filtered_relations:
            return []
        
        num_relations = len(self.filtered_relations)
        num_primes = len(self.factor_base)
        
        matrix: List[List[int]] = []
        
        for rel in self.filtered_relations:
            row = [0] * num_primes
            
            # Handle 'r_factors' and 's_factors' (naive approach)
            for p in rel.get('r_factors', {}):
                if p in self.factor_base:
                    row[self.factor_base.index(p)] = rel['r_factors'][p] % 2
            
            for p in rel.get('s_factors', {}):
                if p in self.factor_base:
                    row[self.factor_base.index(p)] = (
                        row[self.factor_base.index(p)] + rel['s_factors'][p]
                    ) % 2
            
            # Handle 'factors' (quadratic sieve) - combine both sides
            for p in rel.get('factors', []):
                if isinstance(p, tuple):
                    prime, exp = p
                    if prime in self.factor_base:
                        row[self.factor_base.index(prime)] = (
                            row[self.factor_base.index(prime)] + exp
                        ) % 2
                elif isinstance(p, int):
                    if p in self.factor_base:
                        row[self.factor_base.index(p)] = (
                            row[self.factor_base.index(p)] + 1
                        ) % 2
            
            matrix.append(row)
        
        return matrix
