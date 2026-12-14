# semver.py (Semantic Versioning 2.0.0)
- `parse(v)` -> `(major, minor, patch, prerelease_tuple)`. Format `MAJOR.MINOR.PATCH[-pre.release][+build]`. Numeric parts have no leading zeros. Anything else (including `v1.2.3`, `1.2`, `1.2.3-`, empty) raises ValueError.
- `compare(a, b)` -> -1, 0 or 1 using semver precedence: a release is greater than its prerelease; prerelease identifiers compare left to right, numeric ones numerically, numeric < alphanumeric, and when all shared identifiers are equal the longer list is greater. Build metadata is ignored.
- `sort_versions(versions)` -> new list in ascending precedence.
- `satisfies(version, constraint)`: constraint is one of an exact version, `^X.Y.Z`, `~X.Y.Z`, `>=V`, `<=V`, `>V`, `<V`.
  - `^`: `>=X.Y.Z` and below the next change of the left-most non-zero part (`^1.2.3` -> `<2.0.0`, `^0.2.3` -> `<0.3.0`, `^0.0.3` -> `<0.0.4`).
  - `~X.Y.Z`: `>=X.Y.Z` and `<X.(Y+1).0`.
  - A version with a prerelease only ever satisfies an exact constraint (by precedence equality), never a range operator.
