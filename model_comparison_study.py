#2nd debug instance with 3 december correction

FREQ_GHZ = 9.3

git_model = _GITModel(FREQ_GHZ)
hybrid_model = _HybridModel(FREQ_GHZ)
nrl_model = _NRLModel(FREQ_GHZ)

models = {
    "GIT": git_model,
    "Hybrid": hybrid_model,
    "NRL": nrl_model
}

results = []

for model_name, model in models.items():
    for pol in ["HH", "VV"]:

        if model_name == "NRL":
            sigma0 = model.sigma0(
                GRAZING_DEG, SEA_STATE, WIND_SPEED, WIND_ASPECT_DEG, pol
            )
        else:
            sigma0 = model.sigma0(
                GRAZING_DEG, SEA_STATE, WIND_SPEED,
                WIND_ASPECT_DEG, pol
            )

        results.append({
            "Model": model_name,
            "Polarization": pol,
            "Sigma0_dB": sigma0,
            "Sigma0_Linear": 10**(sigma0 / 10)
        })

comparison_df = pd.DataFrame(results)
display(comparison_df.round(6))

#==========================Model comparison with grazinf angle parameter sweep====================================

import matplotlib.pyplot as plt

# ============================================================
# FIXED ENVIRONMENTAL AND RADAR PARAMETERS
# ============================================================

FREQ_GHZ = 9.3
SEA_STATE = 3
WIND_SPEED = 3.16 * SEA_STATE**0.8
WIND_ASPECT_DEG = 0.0

GRAZING_ANGLES = np.geomspace(0.2, 10.0, 150)

# ============================================================
# INITIALIZE MODELS
# ============================================================

models = {
    "GIT": _GITModel(FREQ_GHZ),
    "Hybrid": _HybridModel(FREQ_GHZ),
    "NRL": _NRLModel(FREQ_GHZ)
}

# ============================================================
# PARAMETER SWEEP
# ============================================================

results = []

for grazing_deg in GRAZING_ANGLES:

    for model_name, model in models.items():

        for pol in ["HH", "VV"]:

            sigma0_db = model.sigma0(
                grazing_deg,
                SEA_STATE,
                WIND_SPEED,
                WIND_ASPECT_DEG,
                pol
            )

            sigma0_linear = 10.0**(sigma0_db / 10.0)

            results.append({
                "Model": model_name,
                "Polarization": pol,
                "Grazing_deg": grazing_deg,
                "Sigma0_dB": sigma0_db,
                "Sigma0_Linear": sigma0_linear
            })

sweep_df = pd.DataFrame(results)

# ============================================================
# PLOT HH AND VV SEPARATELY
# ============================================================

for pol in ["HH", "VV"]:

    plt.figure(figsize=(10, 6))

    for model_name in models.keys():

        subset = sweep_df[
            (sweep_df["Model"] == model_name) &
            (sweep_df["Polarization"] == pol)
        ]

        plt.plot(
            subset["Grazing_deg"],
            subset["Sigma0_dB"],
            label=model_name,
            linewidth=2
        )

    plt.xscale("log")
    plt.xlabel("Grazing angle (degrees)")
    plt.ylabel(r"Normalized backscatter coefficient $\sigma^0$ (dB)")
    plt.title(
        f"{pol} Backscatter vs Grazing Angle\n"
        f"{FREQ_GHZ} GHz | Sea State {SEA_STATE} | "
        f"Wind Aspect {WIND_ASPECT_DEG}°"
    )

    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

# ============================================================
# SAVE NUMERICAL RESULTS
# ============================================================

sweep_df.to_csv("sea_clutter_grazing_angle_sweep.csv", index=False)

print("Sweep completed.")
print(f"Frequency       : {FREQ_GHZ} GHz")
print(f"Sea state       : {SEA_STATE}")
print(f"Wind speed      : {WIND_SPEED:.3f} m/s")
print(f"Wind aspect     : {WIND_ASPECT_DEG} degrees")
print(f"Grazing angles  : {GRAZING_ANGLES.min():.2f} to "
      f"{GRAZING_ANGLES.max():.2f} degrees")
print(f"Total results   : {len(sweep_df)}")


