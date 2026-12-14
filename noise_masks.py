"""Generate confidence (noise) masks for PFAS raster patches across sampling years.

The confidence score combines local land cover, distance to potential sources,
D8 downstream connectivity, and proximity to observed sample labels.
Raster band indices below are zero-based, as in the original implementation.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import rasterio
from rasterio.windows import Window
from scipy.ndimage import convolve


# Configuration
DEFAULT_YEAR = 2022

# Filename prefixes and Excel files from the original multi-year script.
# The legacy unqualified "train_sep_patch_" prefix represents 2018.
YEAR_PREFIXES = {
    "train_sep_2022_patch_": 2022,
    "train_sep_2008_patch_": 2008,
    "train_sep_patch_": 2018,
    "train_sep_2013_patch_": 2013,
    "train_sep_2024_patch_": 2024,
}
COORDINATE_FILES = {
    2008: Path("2008_new.xlsx"),
    2013: Path("2013_new.xlsx"),
    2018: Path("2018_new.xlsx"),
    2022: Path("2022_new.xlsx"),
    2024: Path("filtered_2024.xlsx"),
}
PATCH_SIZE = 256
WINDOW_SIZE = 42
IGNORE_LABEL = 2
DISTANCE_BANDS = slice(1, 40)  # 39 distance bands (indices 1–39)
FLOW_DIRECTION_BAND = 40
SAMPLE_DECAY_LENGTH = 70.0  # pixels

LAND_COVER_PROBABILITIES = {
    24: 0.9, 23: 0.8, 22: 0.7, 21: 0.6,
    82: 0.5, 81: 0.4, 90: 0.3, 95: 0.2,
    43: 0.1, 42: 0.1, 41: 0.1, 52: 0.1, 51: 0.1,
    73: 0.1, 74: 0.1, 72: 0.1, 71: 0.1,
    31: 0.05, 11: 0.05, 12: 0.01,
}
DEFAULT_LAND_COVER_PROBABILITY = 0.1

# D8 flow directions, expressed as (row offset, column offset).
FLOW_DIRECTIONS = {
    64: (-1, 0), 128: (-1, 1), 1: (0, 1), 2: (1, 1),
    4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1),
}
FLOW_MATCH = 0.9
FLOW_MISMATCH = 0.3
FLOW_BACKGROUND = 0.2

# Weights for land cover, source distance, flow and sample proximity.
# Paper Sec. 4.3, Eq. (3): land cover, discharger proximity, D8 flow,
# and sampled-point proximity contribute 20%, 40%, 30%, and 10%.
WEIGHTS = (0.2, 0.4, 0.3, 0.1)

LOGGER = logging.getLogger(__name__)


# Sec. 4.3 and Appendix B: local land-cover prior from categorical NLCD
# scores, averaged in a fixed spatial window around each water pixel.
def precompute_land_cover_probabilities(image, window_size=WINDOW_SIZE):
    """Compute local mean land-cover scores using a zero-padded box filter."""
    land_cover = image[0]
    probabilities = np.full(land_cover.shape, DEFAULT_LAND_COVER_PROBABILITY)
    for code, probability in LAND_COVER_PROBABILITIES.items():
        probabilities[land_cover == code] = probability
    kernel = np.ones((window_size, window_size))
    return convolve(probabilities, kernel, mode="constant", cval=0) / window_size**2


def compute_distance_ranges(distance_bands):
    """Return the minimum and maximum of each distance band within a patch."""
    return [(band.min(), band.max()) for band in distance_bands]


# Appendix B, source-proximity term: smaller normalized distance to a
# potential discharge source supports positive labels; invert for negatives.
def distance_probability(distance_bands, ranges, row, col, label):
    """Average inverse normalized distance, complemented for class 0."""
    normalized = [
        (np.asarray(band[row, col]) - minimum) / (maximum - minimum)
        if maximum > minimum else np.zeros_like(band[row, col])
        for band, (minimum, maximum) in zip(distance_bands, ranges)
    ]
    score = np.sum([1 / (1 + distance) for distance in normalized]) / len(normalized)
    return score if label == 1 else 1 - score


def extract_sample_patch(source, lat, lon, patch_size, transformer):
    """Read a patch from the raster containing year-encoded sample labels."""
    x, y = transformer.transform(lon, lat)
    row, col = source.index(x, y)
    half = patch_size // 2
    window = Window(col - half, row - half, patch_size, patch_size)
    return source.read(1, window=window)


def infer_sample_year(base_name):
    """Infer the sampling year from the original filename conventions.

    Also accept equivalent test prefixes and the original embedded-2022
    fallback. Unknown filenames raise an error instead of reusing stale state.
    """
    name = base_name.strip().lower()
    for prefix, year in YEAR_PREFIXES.items():
        test_prefix = prefix.replace("train_", "test_", 1)
        if name.startswith((prefix, test_prefix)):
            return year
    if "train_sep_2022_patch_" in name or "test_sep_2022_patch_" in name:
        return 2022
    raise ValueError(f"Unrecognized sampling-year prefix: {base_name}")


def decode_sample_label(value, year=DEFAULT_YEAR):
    """Find the first five-digit YYYY-class segment for the requested year.

    Multiple observations may be concatenated in a single raster cell.
    Unmatched cells return None rather than retaining a previous cell's match.
    """
    if value == IGNORE_LABEL or not np.isfinite(value) or value < 0:
        return None
    if value != int(value):
        return None
    encoded = str(int(value))
    for start in range(0, len(encoded), 5):
        segment = encoded[start:start + 5]
        if len(segment) == 5 and segment[:4] == str(year):
            return int(segment[-1])
    return None


# Appendix B, sample-distance prior: confidence decays with distance to
# measured points, accounting for whether the neighboring label agrees.
def sample_proximity_probability(row, col, label, samples):
    """Average exponential confidence over all observed samples in the patch.

    Matching labels use exp(-distance / 70); opposing labels use its complement.
    The original zero-confidence fallback is retained when no samples exist.
    """
    total = 0.0
    for sample_row, sample_col, sample_label in samples:
        distance = np.linalg.norm(np.array([sample_row - row, sample_col - col]))
        confidence = np.exp(-distance / SAMPLE_DECAY_LENGTH)
        if (sample_label == 1 and label == 0) or (sample_label == 0 and label == 1):
            confidence = 1 - confidence
        total += confidence
    return total / len(samples) if samples else 0.0


# Appendix B, downstream-flow prior: follow ArcGIS D8 arrows from each
# measured pixel; weaker increments reflect disagreement with its label.
def assign_downstream_probabilities(flow_direction, noise, mask, row, col):
    """Trace a downstream D8 path and update its label-consistency scores.

    Matching labels add 0.9; opposing labels add 0.3. Scores are capped at 1.
    Propagation stops at ignored cells, boundaries, invalid directions or cycles.
    As in the original, the 0.2 background is applied after each sample trace.
    """
    height, width = mask.shape
    seed_label = mask[row, col]
    visited = set()

    if seed_label in (0, 1):
        while 0 <= row < height and 0 <= col < width:
            if (row, col) in visited or mask[row, col] == IGNORE_LABEL:
                break
            visited.add((row, col))
            label = mask[row, col]
            if label in (0, 1):
                increment = FLOW_MATCH if label == seed_label else FLOW_MISMATCH
                noise[row, col] += increment
            noise[row, col] = min(noise[row, col], 1)
            offset = FLOW_DIRECTIONS.get(flow_direction[row, col])
            if offset is None:
                break
            row += offset[0]
            col += offset[1]

    noise[(mask != IGNORE_LABEL) & (noise == 0)] = FLOW_BACKGROUND
    return noise


# Paper Sec. 4.3, Eq. (3): combine four environmental confidence priors
# to give expanded surface-water labels a reliability weight M_i.
# Measured locations start at full confidence; the remaining weights are
# heuristic proxies, not estimated probabilities of label correctness.
def build_noise_mask(
    image, mask, hazard_mask, sample_patch, window_size=WINDOW_SIZE, *, year=DEFAULT_YEAR,
):
    """Combine the four confidence components for a single raster patch."""
    if mask.ndim != 2 or image.ndim != 3 or image.shape[0] <= FLOW_DIRECTION_BAND:
        raise ValueError("Expected a 2-D mask and an image with at least 41 bands.")
    if not (image.shape[1:] == mask.shape == hazard_mask.shape == sample_patch.shape):
        raise ValueError("Image, masks and sample patch must have the same spatial shape.")

    noise = np.where(hazard_mask != IGNORE_LABEL, 0, 1).astype(np.float32)
    land_cover = precompute_land_cover_probabilities(image, window_size)
    distance_bands = image[DISTANCE_BANDS]
    distance_ranges = compute_distance_ranges(distance_bands)
    flow_direction = image[FLOW_DIRECTION_BAND]
    samples = []

    # The encoded raster retains sampling years and class labels; use the
    # patch's year before propagating confidence along D8 water connections.
    # Discover observed samples and initialize the downstream confidence map.
    for row, col in np.argwhere(sample_patch != IGNORE_LABEL):
        label = decode_sample_label(sample_patch[row, col], year)
        if label is None:
            continue
        samples.append((row, col, label))
        assign_downstream_probabilities(flow_direction, noise, mask, row, col)
        noise[row, col] = 1.0

    # The dense segmentation loss (Eq. (4)) ignores label 2; these values
    # preserve the pre-existing raster-mask conventions during export.
    # Preserve the original handling of ignored pixels in the two masks.
    ignored = mask == IGNORE_LABEL
    noise[ignored & np.isin(hazard_mask, (0, 1))] = 0.0
    noise[ignored & (hazard_mask == IGNORE_LABEL)] = 1.0

    # Eq. (3): combine per-pixel land cover, source distance, hydrologic
    # connectivity, and sample distance using the selected prior weights.
    # Combine confidence components for non-observed, binary-labeled pixels.
    observed = {(row, col) for row, col, _ in samples}
    w_land, w_distance, w_flow, w_sample = WEIGHTS
    for row, col in np.argwhere(np.isin(mask, (0, 1))):
        if (row, col) in observed:
            continue
        label = mask[row, col]
        land_score = land_cover[row, col] if label == 1 else 1 - land_cover[row, col]
        distance_score = distance_probability(distance_bands, distance_ranges, row, col, label)
        sample_score = sample_proximity_probability(row, col, label, samples)
        confidence = (
            w_land * land_score
            + w_distance * distance_score
            + w_flow * noise[row, col]
            + w_sample * sample_score
        )
        noise[row, col] = np.clip(confidence, 0, 1)

    LOGGER.info("Observed samples in patch: %d", len(samples))
    return noise


def load_image(path):
    with rasterio.open(path) as source:
        return source.read()


def load_mask(path):
    with rasterio.open(path) as source:
        return source.read(1)


def save_noise_mask(path, noise):
    """Save a single-band float32 TIFF, retaining the original output format."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w", driver="GTiff", height=noise.shape[0], width=noise.shape[1],
        count=1, dtype=noise.dtype,
    ) as destination:
        destination.write(noise, 1)


# Sec. 4.1 and Sec. 4.3: match each image patch with its labels, year,
# and original measurement before writing the M_i raster for training.
def create_noise_masks(
    image_dir, mask_dir, mask_haz_dir, output_dir, window_size=WINDOW_SIZE,
    patch_size=PATCH_SIZE, *, sample_raster, reference_raster, coordinate_files=None,
):
    """Generate masks, selecting the coordinate table and labels per filename."""
    image_dir, mask_dir, mask_haz_dir, output_dir = map(
        Path, (image_dir, mask_dir, mask_haz_dir, output_dir)
    )
    files_by_year = {**COORDINATE_FILES, **(coordinate_files or {})}
    coordinates_by_year = {}
    with rasterio.open(reference_raster) as reference:
        reference_crs = reference.crs
        transformer = pyproj.Transformer.from_crs("EPSG:4326", reference_crs, always_xy=True)

    with rasterio.open(sample_raster) as sample_source:
        if sample_source.crs is not None and sample_source.crs != reference_crs:
            raise ValueError("Sample and reference rasters must use the same CRS.")
        for image_path in sorted(image_dir.glob("*_merged.tif")):
            base_name = image_path.name.removesuffix("_merged.tif")
            mask_name = f"{base_name}_mask.tif"
            mask_path = mask_dir / mask_name
            hazard_path = mask_haz_dir / mask_name
            if not mask_path.is_file() or not hazard_path.is_file():
                LOGGER.warning("Skipping %s: missing matching mask", image_path.name)
                continue

            try:
                year = infer_sample_year(base_name)
            except ValueError as exc:
                LOGGER.warning("Skipping %s: %s", image_path.name, exc)
                continue
            if year not in coordinates_by_year:
                coordinates_by_year[year] = pd.read_excel(files_by_year[year])
            coordinates = coordinates_by_year[year]
            index = int(base_name.rsplit("_", 1)[-1])
            lat = coordinates.at[index, "Latitude"]
            lon = coordinates.at[index, "Longitude"]
            sample_patch = extract_sample_patch(sample_source, lat, lon, patch_size, transformer)
            mask = load_mask(mask_path)
            hazard_mask = mask if mask_path == hazard_path else load_mask(hazard_path)
            noise = build_noise_mask(
                load_image(image_path), mask, hazard_mask, sample_patch, window_size, year=year,
            )
            save_noise_mask(output_dir / mask_name, noise)
            LOGGER.info("Processed %s", image_path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/path"))
    parser.add_argument("--year", type=int, choices=sorted(COORDINATE_FILES), default=DEFAULT_YEAR,
                        help="Year used in the default split directory names; labels are inferred per patch.")
    parser.add_argument("--coordinates-file", type=Path,
                        help="Override the Excel file for --year.")
    parser.add_argument("--image-dir", type=Path, help="Override the image directory for a single split.")
    parser.add_argument("--mask-dir", type=Path, help="Override the label-mask directory for a single split.")
    parser.add_argument("--hazard-mask-dir", type=Path, help="Override the hazard-mask directory for a single split.")
    parser.add_argument("--output-dir", type=Path, help="Override the output directory for a single split.")
    parser.add_argument("--sample-raster", type=Path)
    parser.add_argument("--reference-raster", type=Path)
    parser.add_argument("--split", choices=("train", "test", "both"), default="both")
    parser.add_argument("--patch-size", type=int, default=PATCH_SIZE)
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE)
    parser.add_argument("--output-dir-name", default="noise_masks_dirdownaaaaaa_whole1")
    args = parser.parse_args()
    if args.patch_size <= 0 or args.window_size <= 0:
        parser.error("Patch size and window size must be positive.")

    if args.split == "both" and any((args.image_dir, args.mask_dir, args.hazard_mask_dir, args.output_dir)):
        parser.error("Directory overrides require --split train or --split test.")
    coordinate_files = {args.year: args.coordinates_file} if args.coordinates_file else None

    logging.basicConfig(
        filename="noise_masking_whole.log", level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    splits = ("train", "test") if args.split == "both" else (args.split,)
    for split in splits:
        split_dir = args.data_root / f"{split}_{args.year}"
        image_dir = args.image_dir or split_dir / f"{split}_dup_flow"
        mask_dir = args.mask_dir or split_dir / "masks"
        hazard_mask_dir = args.hazard_mask_dir or mask_dir
        output_dir = args.output_dir or split_dir / args.output_dir_name
        if not all(directory.is_dir() for directory in (image_dir, mask_dir, hazard_mask_dir)):
            parser.error(f"Missing input directories for {split}: {image_dir}, {mask_dir}, {hazard_mask_dir}. "
                         "Use the directory overrides if your dataset has a different layout.")
        create_noise_masks(
            image_dir, mask_dir, hazard_mask_dir, output_dir, args.window_size, args.patch_size,
            coordinate_files=coordinate_files,
            sample_raster=args.sample_raster or args.data_root / "masks_new1.tif",
            reference_raster=args.reference_raster or args.data_root / "2022_nlcd_aligned.tif",
        )


if __name__ == "__main__":
    main()
