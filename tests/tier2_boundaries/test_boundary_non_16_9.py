"""Tier 2: Boundary & Edge Cases - Non-16:9 Input Resolution Scaling.

Verifies:
- Input video resolutions: 1920x1200 (16:10), 1280x720 (720p), 1440x1080 (4:3), 2560x1080 (21:9 ultra-wide).
- Dynamic crop calculator produces exact 9:10 aspect ratio for gameplay to scale into 1080x1200.
- Stacked short maintains strictly 1080x1920 (9:16) vertical layout with square pixels (SAR 1:1).
"""

import pytest
from src.video_engine.renderer import build_corrected_split_filtergraph


@pytest.mark.parametrize(
    "src_w,src_h,expected_gameplay_crop",
    [
        (1920, 1080, "crop=w=972:h=1080:x=474:y=0"),  # 16:9 standard
        (1920, 1200, "crop=w=1080:h=1200:x=420:y=0"),  # 16:10 aspect
        (1280, 720, "crop=w=648:h=720:x=316:y=0"),     # 720p 16:9
        (1440, 1080, "crop=w=972:h=1080:x=234:y=0"),   # 4:3 HD
        (2560, 1080, "crop=w=972:h=1080:x=794:y=0"),   # 21:9 ultra-wide
    ],
)
def test_boundary_non_16_9_crop_math(src_w: int, src_h: int, expected_gameplay_crop: str):
    """Asserts layout composer correctly computes centered crop for varied input aspect ratios."""
    fg = build_corrected_split_filtergraph(
        source_width=src_w,
        source_height=src_h,
        top_crop=(int(src_w * 0.7), int(src_h * 0.5), int(src_w * 0.25), int(src_h * 0.4)),
        target_width=1080,
        target_height=1920,
        facecam_h=720,
        gameplay_h=1200,
    )

    # Invariants verification
    assert expected_gameplay_crop in fg, f"Expected '{expected_gameplay_crop}' for {src_w}x{src_h}, got:\n{fg}"
    assert "scale=1080:1200,setsar=1:1" in fg
    assert "vstack=inputs=2,setsar=1:1,setdar=9/16" in fg
