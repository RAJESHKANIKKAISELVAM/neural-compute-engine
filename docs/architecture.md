# Tensor architecture

The static `nce` library depends only on the C++ standard library. Shape
arithmetic is separate from storage so future operators can validate output
shapes before allocating memory.

## Shape and indexing

A shape holds unsigned axis lengths. Validate signed input before conversion
to `std::size_t`. Rank zero represents a scalar with one value. Any zero
extent makes the tensor empty, even if other extents are large.

For dimensions [2, 3, 4], index [1, 1, 2] maps to (1 × 3 + 1) × 4 + 2 = 18.
The last axis is contiguous. Checked indexing costs O(rank) and allocates
no storage on the valid path.

| Condition | Result |
| --- | --- |
| Wrong number of indices | `std::invalid_argument` |
| Index outside an axis or into an empty tensor | `std::out_of_range` |
| Element or byte product exceeds size_t | `std::overflow_error` |
| Element count exceeds vector capacity limit | `std::length_error` |
| Insufficient allocation memory | `std::bad_alloc` |

## Ownership

Each tensor owns contiguous IEEE 754 float32 values in a vector. Construction
zero-fills by default. Copies own independent values. Moving transfers the
buffer and leaves the source with shape [0]. Preparing that empty shape may
allocate, so move construction can throw.

Use `at` for checked access. Use `data` only within the range [0, size).
Treat pointers as borrowed and reacquire them after assignment or moving.
`bytes` counts the active element payload only. Shape metadata, vector
capacity, allocation overhead and process memory are separate costs.
