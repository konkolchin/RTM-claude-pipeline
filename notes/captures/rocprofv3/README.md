# rocprofv3 output, captured live (fixture for adapters/provenance.py)

- command: `ROCR_VISIBLE_DEVICES=GPU-3b0e1119eaef27ea rocprofv3 --kernel-trace --output-format csv -d trace -o run -- vti2d_FD_RTM kind=1`
  (the scratch HIP translation of the pinned upstream, work/scratch-tree; case vti2d_FD of adapters/rtm_cases.py)
- date (UTC): 2026-12-19T11:49:28Z
- host: amd-rx7900xtx, ROCm 7.0.2,              version: 1.0.0
- files: run_agent_info.csv (whole), run_kernel_trace.head40.csv (header + first 39 of 50185 dispatch rows)
- observed: every dispatch on "Agent 1" = agent_info Logical_Node_Id 1, Name gfx1100,
  Product_Name "Radeon RX 7900 XTX"; per-step kernels dispatched 10005 times = nt 2001 x 5 shots.
  agent_info lists the masked-out iGPU (gfx1036) too; it carries no UUID column.
