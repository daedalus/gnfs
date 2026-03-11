# GNFS - General Number Field Sieve

A Python implementation of the General Number Field Sieve (GNFS) algorithm for integer factorization.

## Features

- **Polynomial Selection** - Skewness optimization and Murphy E-score
- **Quadratic Sieving** - Efficient relation collection
- **Filtering** - Build sparse matrix from relations
- **Block Lanczos** - Krylov subspace method for linear algebra
- **Square Root Stage** - Extract factors from null space
- **Metrics** - Detailed timing and performance tracking

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Factor a number

```bash
python gnfs.py 123456789012345678901234567890
```

### Verbose output (multiple -v for more detail)

```bash
python gnfs.py -v 123456789012345678901234567890
python gnfs.py -vv 123456789012345678901234567890
python gnfs.py -vvv 123456789012345678901234567890
```

### Generate and factor a semiprime

```bash
python gnfs.py --semiprime 40
python gnfs.py -v --semiprime 50
```

### Run tests

```bash
python gnfs.py --test
```

### Run benchmarks

```bash
python gnfs.py --bench
python gnfs.py --bench 60  # up to 60 bits
```

## Project Structure

```
gnfs/
├── gnfs.py           # Main orchestrator
├── utils.py          # Utilities (primality, GCD, Pollard-Rho, Metrics)
├── polynomial.py     # Polynomial selection
├── sieve.py          # Quadratic sieving
├── filter.py         # Relation filtering
├── linalg.py         # Block Lanczos (Krylov)
├── sqrt.py          # Square root stage
└── tests/
    ├── __init__.py
    ├── test_unit.py       # Unit tests
    ├── test_functional.py # Functional tests
    └── test_benchmark.py  # Benchmark tests
```

## Command Line Options

| Option | Description |
|--------|-------------|
| `number` | Integer to factor |
| `-v, --verbose` | Increase verbosity (can stack: -v, -vv, -vvv) |
| `-q, --quiet` | Quiet mode |
| `--test` | Run functional tests |
| `--bench` | Run bitsize benchmark |
| `--semiprime BITS` | Generate and factor BITS-bit semiprime |

## Verbosity Levels

- `-v` (log_level=2): Stage names, basic metrics
- `-vv` (log_level=3): Detailed stage times, percentages
- `-vvv` (log_level=4): Full debug output

## Architecture

The GNFS algorithm works in stages:

1. **Polynomial Selection** - Find optimal polynomial f(x) = ax² + bx + c
2. **Sieving** - Collect (a,b) pairs where both sides factor over factor base
3. **Filtering** - Build matrix from relations
4. **Linear Algebra** - Find null space using Block Lanczos
5. **Square Root** - Compute √(product of relations) to extract factors

## Testing

```bash
# Run all tests
python -m pytest tests/

# Run specific test module
python -m tests.test_unit
python -m tests.test_functional
python -m tests.test_benchmark
```

## Requirements

- Python 3.8+
- gmpy2 (optional, for faster primality testing)

## License

MIT
