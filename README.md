# Hearing Materials v2: impact sound as an indicator of force-closure grasps

Run in order (CPU only, about 20 minutes total; needs torch, numpy, scipy, scikit-learn, matplotlib):

    python exp_modal.py     # differentiable modal fitting, trains modal material classifier
    python exp_main.py      # PhysicsAudioNet v2 + fusion + force-closure evaluation + trials
    python exp_refine.py    # differentiable grasp refinement
    python demo.py          # two-bowl "put the glass bowl inside" demo
    python figs.py          # all figures -> figs/

Results are written to res_*.json. common.py holds the material physics, sound synthesis,
superquadric geometry and antipodal grasp sampling with mu_min = tan(theta_max).
    python analysis.py      # extra baselines, bootstrap intervals, ECE, matched-attempt trials (uses rows.pkl)

Reproducibility: a clean rerun of every script reproduces all reported numbers exactly (seeds fixed).
