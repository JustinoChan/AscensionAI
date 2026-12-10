"""Continuation gate arms for the run-win-value potion price (2026-12-10): base = stacked mainline (flat POTION_VALUE=10)
vs wpot = HONEST_W_NET=<PRIOR_WPOT> (potions priced by W). Same driver as cont_gate.py (run via runpy)."""
import os, runpy
import boss_prior_gate as G
NET = G.NET
_m = {"HONEST_ROOT_NET": NET, "HONEST_ROOT_C": 5.0, "_ROLL": NET, "HONEST_GAMMA_BOSS": 0.99}
G.VARIANTS = [("base", dict(_m)), ("wpot", dict(_m, HONEST_W_NET=os.environ["PRIOR_WPOT"]))]
runpy.run_path("cont_gate.py", run_name="__main__")
