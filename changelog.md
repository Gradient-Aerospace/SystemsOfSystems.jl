# SystemsOfSystems Change Log

## Unreleased

### Non-Breaking

* Changed error handling to use abbreviated type parameters in long stack traces to keep stack traces manageably short.

## v1.3.0

### Non-Breaking

* Added `SystemsOfSystems.linear_interpolation(a, b, f)` for sample types that need their own interpolation rule.
* Added Orientations extension to enable spherical linear interpolation of orientations in continuous time series.

## v1.2.0

### Non-Breaking

* Added `save_sim_history` and `load_sim_history`.
* Added independent HDF5 history and log format-version checks and writer-package provenance. Existing unversioned logs remain readable; copied HDF5 logs retain their original format and provenance.
* Changed default HDF5 group for `save_log_to_hdf5` from "/" to "/log".
* Added `cleanup_errors` to `SimHistory`.
* Added an API for termination reasons (`finished`, `failed`, `interrupted`, `describe`, and `details`).
* Added `gc_policy` option to `SimOptions`.
* Reduced allocations when logging continuous and discrete outputs with different field types.
* Reduced unnecessary propagation and allocations due to copies when states do not change.
* Changed internal representation of constants to use a Ref to reduce unnecessary allocations when copying non-bits constants.

## v1.1.0

### Non-Breaking

* Added iteration over TimeSeries
* Added `AlwaysTriggeringSchedule`
* Added `Interrupted` stop reason for interruptions like the `InterruptException` resulting from ctrl+c. This is not considered a failure, and `succeeded(history)` will return true for interrupted runs.

### Patch

* Updated compat bounds for OrderedCollections to include 2.0

## v1.0.0

* Initial release
