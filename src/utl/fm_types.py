"""Foundation-model type registry — single source of truth.

Taxonomy (see CONTEXT.md): {AE, VAE} x {SR, MR} x MR pairing variant.
The value travels to MLflow as the lineage tag `fm.type` (ADR-0003
pattern, alongside fm.refit_run_id / fm.arch / fm.dataset). Untagged runs
(meaning `fm_type=None`) are simply unclassified.
"""

FM_TYPES = (
    "AE_SR",
    "VAE_SR",
    "AE_MR_A",
    "AE_MR_B",
    "AE_MR_C",
    "VAE_MR_A",
    "VAE_MR_B",
    "VAE_MR_C",
)

SR_TYPES = ("AE_SR", "VAE_SR")
MULTISCALE_TYPES = tuple(t for t in FM_TYPES if t not in SR_TYPES)

# the four scale versions of an Example, in increasing low-pass order
# (names follow the dataset's model families: model_, model_suave_,
# model_suave2_, model_suave3_)
SCALE_VERSION_NAMES = ("true", "suave", "suave2", "suave3")


def validate_fm_type(value):
    """Validate an fm_type value; None (unclassified) passes through."""
    if value is None:
        return None
    if value not in FM_TYPES:
        raise ValueError(
            "fm_type must be one of %r (got %r)" % (FM_TYPES, value))
    return value


def is_multiscale(value):
    """True when the FM type trains on all four scale versions."""
    return value in MULTISCALE_TYPES
