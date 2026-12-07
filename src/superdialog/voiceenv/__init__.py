"""VoiceEnv: scenario, world, trace and score layer for voice-agent evals.

The core never imports ``superdialog.playbook``; only
``voiceenv.adapters.superdialog`` may, so the package can later move to its
own repo. See docs/plans/2026-12-07-voiceenv-eval-framework-design.md.
"""
