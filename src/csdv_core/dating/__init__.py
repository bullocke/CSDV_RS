"""csdv_core.dating: when inside its NAIP interval was a patch lost?

A patch layer knows two flight dates per patch, two to three years apart. This
package narrows them with Sentinel-2 or Landsat, or leaves them as they are
where the signal is not clear.

  places   the grid of a unit, its stable forest, the patches and the controls
  scenes   one number per patch, date and index from the public scenes
  model    the window of dates, from those numbers alone
  run      the steps of a block: fetch (internet), compute, collect

Guide: docs/guides/dating.md.
"""
