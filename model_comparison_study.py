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
