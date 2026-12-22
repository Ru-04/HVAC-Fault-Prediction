# Fleet simulator instructions: reconstructed, not verbatim

**Status.** This file is a *reconstructed and condensed* version of the instructions that led to the simulators. It was written by Claude Code after the fact and is **not** a verbatim copy of what was typed to the AI. The exact wording is in the owner's messages in the session record (Claude Code transcript of this project), which the owner can paste here if the assessors need the verbatim text. 

**What it covers.** Phase 1 simulator (`src/generate_data.py`, one chiller, 18 months, seed 42; stress set seed 100). The chiller-fleet simulator used for the final model (`src/generate_fleet.py`, development 24 chillers, confirmation fleets, sealed final-test fleets, variants A and B, regular and irregular fault schedules) was written later from follow-up instructions in the same session (Phase 2 brief: fleets, variants A and B, irregular schedules, sealed final tests); those instructions are not reproduced here. Their interpretation is in `docs/improvement/data_generation_report.md` and `phase3/README.md`.

**Where the text is.** The condensed Phase 1 prompt is in `docs/data_generation_prompt.md` (also not word-for-word). The generator code is the authoritative description of what was built: `src/generate_data.py` (one chiller) and `src/generate_fleet.py` (fleet).
