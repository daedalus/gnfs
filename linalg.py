"""
Linear Algebra for GNFS.

Contains:
- Gaussian elimination for finding null space
- Block Lanczos algorithm with Krylov subspace method
- Matrix operations over GF(2)
"""

from typing import List, Tuple, Optional
import random


class LinearAlgebra:
    """Linear algebra operations for GNFS."""
    
    def __init__(self, matrix: List[List[int]]):
        self.matrix = matrix
        self.num_rows = len(matrix)
        self.num_cols = len(matrix[0]) if matrix else 0
        
    def solve(self) -> List[int]:
        """Solve the linear system to find null space."""
        return self.find_null_space(self.matrix)
    
    @staticmethod
    def mat_vec_mul(mat: List[List[int]], vec: List[int]) -> List[int]:
        """Matrix-vector multiplication over GF(2)."""
        if not mat or not vec:
            return []
        n = len(vec)
        result = [0] * n
        for i in range(len(mat)):
            s = sum(mat[i][j] * vec[j] for j in range(n))
            result[i] = s % 2
        return result
    
    @staticmethod
    def mat_mat_mul(A: List[List[int]], B: List[List[int]]) -> List[List[int]]:
        """Matrix-matrix multiplication over GF(2)."""
        if not A or not B:
            return []
        
        rows_a = len(A)
        cols_a = len(A[0])
        cols_b = len(B[0])
        
        result = [[0] * cols_b for _ in range(rows_a)]
        
        for i in range(rows_a):
            for k in range(cols_a):
                if A[i][k]:
                    for j in range(cols_b):
                        result[i][j] = (result[i][j] + A[i][k] * B[k][j]) % 2
        
        return result
    
    def find_null_space(self, matrix: List[List[int]]) -> List[int]:
        """
        Find a non-trivial null space vector using Gaussian elimination.
        
        For GNFS: find x such that M * x = 0 (mod 2)
        """
        if not matrix or not matrix[0]:
            return []
        
        m = len(matrix)
        n = len(matrix[0])
        
        # Copy matrix to avoid modifying original
        mat = [row[:] for row in matrix]
        
        # Track which columns are pivot columns
        pivot_cols = []
        
        # Forward elimination
        row = 0
        for col in range(n):
            # Find pivot
            pivot_row = -1
            for r in range(row, m):
                if mat[r][col] == 1:
                    pivot_row = r
                    break
            
            if pivot_row == -1:
                continue
            
            # Swap rows
            mat[row], mat[pivot_row] = mat[pivot_row], mat[row]
            pivot_cols.append(col)
            
            # Eliminate
            for r in range(m):
                if r != row and mat[r][col] == 1:
                    for c in range(col, n):
                        mat[r][c] ^= mat[row][c]
            
            row += 1
            if row >= m:
                break
        
        # Find free variables (non-pivot columns)
        free_cols = [c for c in range(n) if c not in pivot_cols]
        
        if not free_cols:
            return []
        
        # Set free variables to 1 and compute pivot variables
        # This gives us a null space vector
        null_vec = [0] * n
        
        # Set one free variable to 1
        free_col = free_cols[0]
        null_vec[free_col] = 1
        
        # Back-substitute to find pivot variables
        for i, pivot_col in enumerate(pivot_cols):
            # Find the row where this is pivot
            for r in range(m):
                if mat[r][pivot_col] == 1:
                    # Compute value for this pivot variable
                    val = 0
                    for c in range(pivot_col + 1, n):
                        if mat[r][c] == 1 and null_vec[c] == 1:
                            val ^= 1
                    null_vec[pivot_col] = val
                    break
        
        # Return null space vector (only return non-zero)
        if any(null_vec):
            return null_vec
        
        # Try different free variable combinations
        for free_col in free_cols[1:]:
            test_vec = [0] * n
            test_vec[free_col] = 1
            
            for i, pivot_col in enumerate(pivot_cols):
                for r in range(m):
                    if mat[r][pivot_col] == 1:
                        val = 0
                        for c in range(pivot_col + 1, n):
                            if mat[r][c] == 1 and test_vec[c] == 1:
                                val ^= 1
                        test_vec[pivot_col] = val
                        break
            
            if any(test_vec):
                return test_vec
        
        return []
    
    def block_lanczos(self, matrix: List[List[int]], block_size: int = 4, 
                      max_iterations: int = None) -> List[int]:
        """
        Block Lanczos algorithm with Krylov subspace method.
        
        Finds null space vectors of the matrix over GF(2).
        """
        if not matrix or not matrix[0]:
            return []
        
        n = len(matrix[0])
        m = len(matrix)
        
        if max_iterations is None:
            max_iterations = n // 2
        
        # Use multiple random start vectors (Krylov subspace)
        best_null = []
        
        for _ in range(block_size):
            # Start with random vector
            v = [random.randint(0, 1) for _ in range(n)]
            if not any(v):
                v[0] = 1
            
            # Build Krylov subspace: v, Av, A^2v, ...
            krylov = [v]
            current = v
            
            for _ in range(max_iterations):
                # Compute A*v (using M^T * M for symmetry)
                Av = self._compute_Av(matrix, current)
                
                # Orthogonalize against previous vectors
                for prev in krylov:
                    coef = sum(Av[i] * prev[i] for i in range(n)) % 2
                    if coef:
                        for i in range(n):
                            Av[i] ^= prev[i]
                
                if not any(Av):
                    break
                    
                krylov.append(Av)
                current = Av
                
                if len(krylov) > 2:
                    break
            
            # Try to find null space from Krylov vectors
            for kv in krylov:
                # Check if this is a null space vector: M * kv = 0
                if self._is_null_vector(matrix, kv):
                    return kv
            
            # Keep the best candidate (shortest/longest combination)
            if len(krylov) > len(best_null):
                # Combine all Krylov vectors
                candidate = [0] * n
                for kv in krylov:
                    for i in range(n):
                        candidate[i] ^= kv[i]
                if any(candidate):
                    best_null = candidate
        
        return best_null if best_null else self.find_null_space(matrix)
    
    def _compute_Av(self, matrix: List[List[int]], v: List[int]) -> List[int]:
        """Compute A*v where A = M^T * M (mod 2)."""
        n = len(v)
        m = len(matrix)
        
        # Compute M*v
        mv = [0] * m
        for i in range(m):
            mv[i] = sum(matrix[i][j] * v[j] for j in range(n)) % 2
        
        # Compute M^T * (M*v)
        Av = [0] * n
        for i in range(n):
            for j in range(m):
                if matrix[j][i]:
                    Av[i] ^= mv[j]
        
        return Av
    
    def _is_null_vector(self, matrix: List[List[int]], v: List[int]) -> bool:
        """Check if v is in null space: M*v = 0 (mod 2)."""
        if not v or not matrix:
            return False
        
        n = len(v)
        for row in matrix:
            s = sum(row[j] * v[j] for j in range(n)) % 2
            if s != 0:
                return False
        
        return True
    
    @staticmethod
    def gaussian_elimination(matrix: List[List[int]]) -> List[int]:
        """Gaussian elimination to find solution over GF(2)."""
        if not matrix:
            return []
        
        m = len(matrix)
        n = len(matrix[0])
        
        mat = [row[:] for row in matrix]
        
        pivot_row = 0
        for col in range(n):
            pivot_found = False
            for row in range(pivot_row, m):
                if mat[row][col] == 1:
                    mat[pivot_row], mat[row] = mat[row], mat[pivot_row]
                    pivot_found = True
                    break
            
            if not pivot_found:
                continue
            
            for row in range(m):
                if row != pivot_row and mat[row][col] == 1:
                    for j in range(n):
                        mat[row][j] ^= mat[pivot_row][j]
            
            pivot_row += 1
        
        solution = [0] * n
        for row in range(m):
            if all(mat[row][j] == 0 for j in range(n)):
                continue
            lead_col = next((j for j in range(n) if mat[row][j] == 1), None)
            if lead_col is not None:
                solution[lead_col] = 1
        
        return solution
