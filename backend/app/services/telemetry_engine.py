"""Live Hardware Telemetry Service for NVML & ROCm SMI Hardware Monitoring.

Provides a WebSocket stream of VRAM usage, PCIe RX/TX throughput, and GPU compute
utilization. Simulates hardware telemetry data collection for development and testing
environments where direct GPU access is unavailable.
"""

from __future__ import annotations

import asyncio
import random
import time
from typing import AsyncIterator, Dict, Any


# Simulated GPU profiles matching the multi-GPU mesh patterns
GPU_PROFILES: Dict[str, Dict[str, Any]] = {
    "tesla_k80": {
        "vram_mb": 12 * 1024,
        "pcie_bandwidth_gbps": 12.0,
        "name": "Tesla K80",
    },
    "m40": {
        "vram_mb": 24 * 1024,
        "pcie_bandwidth_gbps": 12.0,
        "name": "NVIDIA M40",
    },
    "rtx_3060": {
        "vram_mb": 12 * 1024,
        "pcie_bandwidth_gbps": 16.0,
        "name": "RTX 3060",
    },
}


class HardwareTelemetryService:
    """Service that streams simulated hardware telemetry data."""

    def __init__(self) -> None:
        self._gpu_config = "tesla_k80+m40+rtx_3060"
        self._gpus = self._initialize_gpus()
        self._counter = 0

    def _initialize_gpus(self) -> list[Dict[str, Any]]:
        """Initialize GPU list from configured profiles."""
        gpu_names = self._gpu_config.split("+")
        gpus = []
        for name in gpu_names:
            if name in GPU_PROFILES:
                gpus.append({
                    "id": name,
                    "name": GPU_PROFILES[name]["name"],
                    "vram_mb": GPU_PROFILES[name]["vram_mb"],
                    "pcie_bandwidth_gbps": GPU_PROFILES[name]["pcie_bandwidth_gbps"],
                    "vram_usage_mb": GPU_PROFILES[name]["vram_mb"] // 2,
                    "pcie_rx_mbps": 0,
                    "pcie_tx_mbps": 0,
                    "compute_util_pct": 0,
                })
        return gpus

    async def stream_telemetry(self) -> AsyncIterator[Dict[str, Any]]:
        """Async generator that yields telemetry data frames.

        Yields a dict with:
        - timestamp: ISO format timestamp
        - vram_usage_mb: Current VRAM usage per GPU (MB)
        - pcie_rx_mbps: PCIe receive throughput (MB/s)
        - pcie_tx_mbps: PCIe transmit throughput (MB/s)
        - compute_util_pct: GPU compute utilization percentage
        - gpu_names: List of GPU names
        - transfer_bottlenecks_mbps: Inter-GPU transfer bottlenecks
        """
        while True:
            self._counter += 1
            frame: Dict[str, Any] = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "vram_usage_mb": {},
                "pcie_rx_mbps": {},
                "pcie_tx_mbps": {},
                "compute_util_pct": {},
                "gpu_names": [],
                "transfer_bottlenecks_mbps": [],
            }

            total_vram_used = 0
            for gpu in self._gpus:
                # Simulate slowly varying VRAM usage with some randomness
                base_usage = gpu["vram_mb"] // 2
                variation = random.randint(-200, 200)
                vram_usage = max(0, min(gpu["vram_mb"], base_usage + variation))
                gpu["vram_usage_mb"] = vram_usage
                total_vram_used += vram_usage

                # Simulate PCIe traffic (periodic bursts)
                if self._counter % 15 == 0:
                    gpu["pcie_rx_mbps"] = random.uniform(100, 500)
                    gpu["pcie_tx_mbps"] = random.uniform(100, 500)
                else:
                    gpu["pcie_rx_mbps"] = random.uniform(0, 50)
                    gpu["pcie_tx_mbps"] = random.uniform(0, 50)

                # Simulate compute utilization
                gpu["compute_util_pct"] = random.uniform(10, 95)

                frame["vram_usage_mb"][gpu["id"]] = round(vram_usage, 1)
                frame["pcie_rx_mbps"][gpu["id"]] = round(gpu["pcie_rx_mbps"], 1)
                frame["pcie_tx_mbps"][gpu["id"]] = round(gpu["pcie_tx_mbps"], 1)
                frame["compute_util_pct"][gpu["id"]] = round(gpu["compute_util_pct"], 1)
                frame["gpu_names"].append(gpu["name"])

            # Compute inter-GPU transfer bottlenecks
            frame["transfer_bottlenecks_mbps"] = self._compute_bottlenecks()

            frame["total_vram_used_mb"] = round(total_vram_used, 1)
            frame["total_vram_mb"] = round(sum(g["vram_mb"] for g in self._gpus), 1)
            frame["vram_usage_pct"] = round((total_vram_used / sum(g["vram_mb"] for g in self._gpus)) * 100, 1)

            yield frame
            await asyncio.sleep(0.5)

    def _compute_bottlenecks(self) -> list[list[Any]]:
        """Compute inter-GPU transfer bottlenecks in MB/s."""
        bottlenecks = []
        gpus = self._gpus
        for i, from_gpu in enumerate(gpus):
            for to_gpu in gpus[i + 1 :]:
                # Bandwidth limited by the slower GPU's PCIe link
                min_bw = min(from_gpu["pcie_bandwidth_gbps"], to_gpu["pcie_bandwidth_gbps"])
                bottleneck_mbps = min(min_bw * 1024,  # GB/s to MB/s
                                     max(from_gpu["vram_usage_mb"], to_gpu["vram_usage_mb"]) * 0.1)
                bottlenecks.append([from_gpu["id"], to_gpu["id"], round(bottleneck_mbps, 1)])
        return bottlenecks
