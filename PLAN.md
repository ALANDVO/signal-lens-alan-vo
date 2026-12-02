# Product development plan

Each round completes one feature or repair. Future items are planned, not implemented claims.

## Current round

real-time-hardware-telemetry

## Roadmap

### layer-pipelined-memory-profiler — Layer-Pipelined Memory Profiler and Layer Batching Engine

Status: done

Acceptance:
- Simulate layer-by-layer parameter loading and VRAM allocation for 70B models on low-VRAM targets
- Compute optimal batch layer chunk sizes based on available GPU VRAM (1.6GB to 24GB)
- Diagnose runtime issues such as DynamicCache, rotary_emb, and ROCm/CUDA configuration faults
- Deterministic offline core execution with SQLite audit trail and persistent simulations
- Advisory LLM analysis adapter supporting OpenAI-compatible, Anthropic, Gemini, and Ollama
- OIDC auth flow with mock test harness and local demo mode
- Combined Profile + Auto-Schedule workflow (`POST /api/profile-and-schedule`) for one-click profiling and optimal batch scheduling

Implementation: `backend/app/main.py`, `backend/app/core/config.py`, `backend/app/core/security.py`, `backend/app/models/schemas.py`, `backend/app/models/database.py`, `backend/app/services/profiler_engine.py`, `backend/app/services/scheduler_engine.py`, `backend/app/services/diagnostic_engine.py`, `backend/app/services/llm_advisory.py`, `backend/app/api/routes.py`, `frontend/src/App.tsx`, `frontend/src/components/MemoryProfiler.tsx`, `frontend/src/components/LayerScheduler.tsx`, `frontend/src/components/DiagnosticConsole.tsx`, `frontend/src/components/AuditLogView.tsx`, `frontend/src/components/ProfileAndSchedule.tsx`, `frontend/src/api/client.ts`

Tests: `backend/tests/test_profiler.py`, `backend/tests/test_scheduler.py`, `backend/tests/test_diagnostics.py`, `backend/tests/test_api.py`, `backend/tests/test_auth.py`, `frontend/src/App.test.tsx`

### export-analysis-results — Export Analysis Results to JSON/CSV

Status: done

Acceptance:
- Export Memory Profiler results (profile + layer breakdown) to JSON and CSV
- Export Layer Scheduler results (schedule + chunks) to JSON and CSV
- Export Diagnostic Console results (issues + compatibility score) to JSON and CSV
- Export Audit Log entries to JSON and CSV
- Include request parameters in exports for reproducibility
- Export buttons integrated into each workflow UI

Implementation: `frontend/src/components/MemoryProfiler.tsx`, `frontend/src/components/LayerScheduler.tsx`, `frontend/src/components/DiagnosticConsole.tsx`, `frontend/src/components/AuditLogView.tsx`, `frontend/src/index.css`

Tests: `frontend/src/App.test.tsx`

### multi-gpu-heterogeneous-mesh — Heterogeneous Multi-GPU Pipeline Partitioning

Status: done

Acceptance:
- Partition transformer layers across asymmetric legacy GPUs (e.g. Tesla K80 + M40 + RTX 3060)
- Compute interconnect PCIe and NVLink bandwidth transfer bottlenecks
- Generate multi-device layer scheduling tables

Implementation: `backend/app/services/multi_gpu_mesh.py`, `backend/app/models/schemas.py`, `backend/app/api/routes.py`

Tests: `backend/tests/test_multi_gpu_mesh.py`, `backend/tests/test_api.py`

### real-time-hardware-telemetry — Live NVML & ROCm SMI Hardware Telemetry Stream

Status: in_progress

Acceptance:
- Stream live VRAM usage, PCIe RX/TX throughput, and GPU compute utilization via WebSocket
- Compare theoretical AirLLM layer transfer speeds against observed real-world disk-to-VRAM transfers

Implementation: `backend/app/api/routes.py (WebSocket endpoint /api/telemetry/stream)`, `backend/app/services/telemetry_engine.py (HardwareTelemetryService)`

Tests: `backend/tests/test_telemetry.py`

---

Alan Vo · [alanvo.net](https://alanvo.net) · [X: @alanvoasi](https://x.com/alanvoasi)
