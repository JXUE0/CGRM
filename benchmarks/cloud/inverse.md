It measures the picture of this problem: the shapes, colors and places in it. The request is the single word analyze.

The result is one JSON object. Read it in this order:

1. `warnings`: what could not be seen or trusted.
2. `units`: the center is `(0,0)`, `1` is half the height, `x` to the right and `y` down, angles clockwise from the right.
3. `semantic.region_count` is how many shapes were found. `semantic.regions` describes the 10 largest: `shape_class`, `color`, position (`cx`, `cy`), `major_radius`, `minor_radius` (half the length and half the width), `margin` (how far those numbers can be off), `angle_deg`, `area_pct`.
   - `convex_polygon` gives its number of `corners`. `convex_shape` is a rounded outline that is neither an ellipse nor a polygon of 8 sides or fewer, such as half a disc.
   - `hole_shape` says what the hole looks like. `ring` is only a round hole in a round shape, and has `inner_radius`.
   - `touches_edge` means that the shape may go on outside the picture.
   - `semantic.small_details` counts what was seen but is too small to measure.
4. `semantic.relations` and `semantic.occlusions`: how they stand to each other. An occlusion starts with `LIKELY` because it is a guess.
5. `palette`, `symmetry_h`, `symmetry_v` (1 is a perfect match).

It works best with logos, diagrams and flat drawings. It does not read text or recognize objects.
