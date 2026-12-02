"""Tests for Live Hardware Telemetry Stream."""

import pytest
import asyncio


def test_telemetry_service_instantiates():
    """HardwareTelemetryService can be instantiated."""
    from backend.app.services.telemetry_engine import HardwareTelemetryService

    service = HardwareTelemetryService()
    assert service is not None
    assert len(service._gpus) > 0


@pytest.mark.asyncio
async def test_telemetry_stream_yields_data():
    """Telemetry stream yields data frames with expected fields."""
    from backend.app.services.telemetry_engine import HardwareTelemetryService

    service = HardwareTelemetryService()
    frames = []

    async def collect():
        async for data in service.stream_telemetry():
            frames.append(data)
            if len(frames) >= 3:
                break

    await asyncio.sleep(2)  # 0.5s * 3 iterations + overhead
    await collect()

    assert len(frames) >= 2, f"Expected at least 2 frames, got {len(frames)}"

    frame = frames[0]
    # Check required top-level fields
    assert "timestamp" in frame
    assert "vram_usage_mb" in frame
    assert "pcie_rx_mbps" in frame
    assert "pcie_tx_mbps" in frame
    assert "compute_util_pct" in frame
    assert "gpu_names" in frame
    assert "transfer_bottlenecks_mbps" in frame
    assert "total_vram_used_mb" in frame
    assert "total_vram_mb" in frame
    assert "vram_usage_pct" in frame

    # Check VRAM usage is within GPU limits
    for gpu_id, vram_mb in frame["vram_usage_mb"].items():
        assert 0 <= vram_mb <= 24 * 1024, f"VRAM {vram_mb}MB out of range for {gpu_id}"

    # Check GPU names are populated
    assert len(frame["gpu_names"]) > 0, "GPU names should be populated"


@pytest.mark.asyncio
async def test_telemetry_frame_structure():
    """Each telemetry frame has correct nested structure."""
    from backend.app.services.telemetry_engine import HardwareTelemetryService

    service = HardwareTelemetryService()
    frames = []

    async def collect():
        async for data in service.stream_telemetry():
            frames.append(data)
            if len(frames) >= 2:
                break

    await asyncio.sleep(2)
    await collect()

    frame = frames[0]

    # Check each GPU has its own entries
    for gpu_id in frame["vram_usage_mb"]:
        assert gpu_id in frame["pcie_rx_mbps"], f"{gpu_id} missing from pcie_rx_mbps"
        assert gpu_id in frame["pcie_tx_mbps"], f"{gpu_id} missing from pcie_tx_mbps"
        assert gpu_id in frame["compute_util_pct"], f"{gpu_id} missing from compute_util_pct"

    # Check bottlenecks structure: list of [from_gpu, to_gpu, bandwidth_mbps]
    for bottleneck in frame["transfer_bottlenecks_mbps"]:
        assert len(bottleneck) == 3, f"Bottleneck should have 3 elements, got {len(bottleneck)}"
        assert isinstance(bottleneck[2], (int, float)), "Bottleneck bandwidth should be numeric"
        assert bottleneck[2] >= 0, "Bottleneck bandwidth should be non-negative"
        assert bottleneck[0] != bottleneck[1], "Bottleneck should not have same GPU source/dest"

    # Check vram_usage_pct is reasonable
    assert 0 <= frame["vram_usage_pct"] <= 100, f"VRAM usage percentage out of range: {frame['vram_usage_pct']}"

    # Check total_vram_mb matches sum of GPU profiles
    expected_total = sum(g["vram_mb"] for g in service._gpus)
    assert abs(frame["total_vram_mb"] - expected_total) < 100, (
        f"total_vram_mb {frame['total_vram_mb']} differs from expected {expected_total}"
    )
