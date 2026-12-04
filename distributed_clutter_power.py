class DistributedClutterPower:

    C = 3e8

    def __init__(
        self,
        freq_ghz,
        bandwidth_hz,
        tx_power_w,
        antenna_gain_dbi,
        azimuth_beamwidth_deg,
        system_losses_db=0.0
    ):

        self.freq_hz = freq_ghz * 1e9
        self.wavelength = self.C / self.freq_hz

        self.bandwidth_hz = bandwidth_hz
        self.range_resolution = self.C / (2.0 * bandwidth_hz)

        self.tx_power_w = tx_power_w
        self.antenna_gain = 10**(antenna_gain_dbi / 10.0)

        self.azimuth_beamwidth_rad = np.deg2rad(
            azimuth_beamwidth_deg
        )

        self.system_losses = 10**(system_losses_db / 10.0)

    def resolution_cell_area(self, slant_range_m, grazing_deg):

        grazing_rad = np.deg2rad(grazing_deg)

        if not (0 < grazing_deg <= 90):
            raise ValueError("Grazing angle must be between 0 and 90 degrees.")

        delta_ground = (
            self.range_resolution / np.sin(grazing_rad)
        )

        delta_azimuth = (
            slant_range_m * self.azimuth_beamwidth_rad
        )

        area = delta_ground * delta_azimuth

        return area

    def calculate(
        self,
        sigma0_db,
        slant_range_m,
        grazing_deg
    ):

        sigma0_linear = 10**(sigma0_db / 10.0)

        area = self.resolution_cell_area(
            slant_range_m,
            grazing_deg
        )

        clutter_rcs = sigma0_linear * area

        received_power_w = (
            self.tx_power_w
            * self.antenna_gain**2
            * self.wavelength**2
            * clutter_rcs
            /
            (
                (4.0 * np.pi)**3
                * slant_range_m**4
                * self.system_losses
            )
        )

        received_power_dbw = 10.0 * np.log10(
            max(received_power_w, 1e-300)
        )

        return {
            "sigma0_linear": sigma0_linear,
            "cell_area_m2": area,
            "clutter_rcs_m2": clutter_rcs,
            "received_power_w": received_power_w,
            "received_power_dbw": received_power_dbw,
            "received_power_dbm": received_power_dbw + 30.0
        }



# Radar configuration

FC_GHZ = 9.3
BANDWIDTH_HZ = 4e9

# Replace these with the actual radar parameters
TX_POWER_W = 1e3
ANTENNA_GAIN_DBI = 11.6
AZIMUTH_BEAMWIDTH_DEG = 11.6
SYSTEM_LOSSES_DB = 2.5

# Observation geometry
SLANT_RANGE_M = 10000.0
GRAZING_DEG = 2.0

# Example: use GIT HH at the selected grazing angle
git_model = _GITModel(FC_GHZ)

SEA_STATE = 3
WIND_SPEED = 3.16 * SEA_STATE**0.8
WIND_ASPECT_DEG = 0.0

SIGMA0_HH_DB = git_model.sigma0(
    GRAZING_DEG,
    SEA_STATE,
    WIND_SPEED,
    WIND_ASPECT_DEG,
    "HH"
)

print("GIT HH sigma0:", SIGMA0_HH_DB, "dB")

power_model = DistributedClutterPower(
    freq_ghz=FC_GHZ,
    bandwidth_hz=BANDWIDTH_HZ,
    tx_power_w=TX_POWER_W,
    antenna_gain_dbi=ANTENNA_GAIN_DBI,
    azimuth_beamwidth_deg=AZIMUTH_BEAMWIDTH_DEG,
    system_losses_db=SYSTEM_LOSSES_DB
)

power_result = power_model.calculate(
    sigma0_db=SIGMA0_HH_DB,
    slant_range_m=SLANT_RANGE_M,
    grazing_deg=GRAZING_DEG
)

print(power_result)
