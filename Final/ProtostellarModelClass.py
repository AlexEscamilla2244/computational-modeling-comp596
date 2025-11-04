import numpy as np
import pandas as pd
from astro_constants import eV, M_sun, R_sun, one_year, G, sigma, L_sun
from ODEIntegrator import ODEIntegrator  

# Local constants
m_H   = 1.6735575e-24           # Hydrogen mass (g)
psi_I = 13.6 * eV / m_H         # Ionization energy per gram
psi_M =  2.2 * eV / m_H         # Molecular binding energy per gram
psi_D = 100. * eV / m_H         # Deuterium burning energy per gram
T_H   = 3500.0                  # Hayashi effective temperature (K)

class ProtostellarEvolution:
    """
    High-level driver for protostellar evolution:
    - compute polytropic indices
    - integrate ODE
    - package results into DataFrames for old, offner, hosokawa
    """

    def __init__(
        self,
        Mdot,
        f_acc    = 0.75,
        step_lnM = 0.01,
        M_final  = 50.0 * M_sun,
        method   = "rk4",
        tol      = 1e-6,
        safety   = 0.9
    ):
        self.Mdot     = Mdot
        self.f_acc    = f_acc
        self.step_lnM = step_lnM
        self.M_final  = M_final
        self.method   = method.lower()
        self.tol      = tol
        self.safety   = safety

    @staticmethod
    def compute_n_old(Mdot):
        """
        Compute the "old" polytropic index based solely on Mdot:
          - Mdot ≤ 1e-5 M_sun/yr, n = 1.5
          - Mdot ≥ 1e-4 M_sun/yr, n = 3.0
          - Intermediate: log-linear interpolation
        """
        low  = 1e-5 * M_sun / one_year
        high = 1e-4 * M_sun / one_year
        if Mdot <= low:
            return 1.5
        if Mdot >= high:
            return 3.0
        frac = (np.log10(Mdot) - np.log10(low)) / (np.log10(high) - np.log10(low))
        return 1.5 + frac * (3.0 - 1.5)

    @staticmethod
    def compute_n_offner(Mdot):
        """
        Compute Offner+09 polytropic index, clipped to [1.5, 3.0].
        """
        x = np.log10(Mdot / (1e-4 * M_sun / one_year))
        return float(np.clip(5.0 - 3.0/(1.475 + 0.07*x), 1.5, 3.0))

    @staticmethod
    def compute_n_hosokawa(Mdot):
        """
        Compute Hosokawa+09 initial polytropic index:
          - n = 2.5 for Mdot < or = to 1e-5 M_sun/yr
          - n = 2.5 + 0.25 log10(Mdot/1e-5) otherwise
        """
        thresh = 1e-5 * M_sun / one_year
        if Mdot <= thresh:
            return 2.5
        return 2.5 + 0.25 * np.log10(Mdot/thresh)

    @staticmethod
    def L_ms(m):
        """
        Main sequence luminosity fit for L_ms, from Tout et al. (1996).
        Below 0.08 M_sun L_ms= 0.
        """
        M_arr = np.atleast_1d(m).astype(float)
        a,b,c,d,e,f,g = (
            0.39704170, 8.52762600, 0.00025546,
            5.43288900, 5.56357900, 0.78866060, 0.00586685
        )
        num = a * M_arr**5.5 + b * M_arr**11
        den = c + M_arr**3 + d * M_arr**5 + e * M_arr**7 + f * M_arr**8 + g * M_arr**9.5
        L = num / den
        return np.where(M_arr >= 0.08, L, 0.0)

    def dlnR_dlnM_rhs(self, model="old"):
        """
        Return rhs(lnM, lnR) for d(lnR)/d(lnM), under three models:
          - "old":      fixed n polytrope
          - "offner":   Offner+09 fit (with f_k=0.5, includes L_disk)
          - "hosokawa": Hosokawa+09 fit for new n
        """
        mdl = model.lower()
        if   mdl == "old":
            n_eff = self.compute_n_old(self.Mdot)
        elif mdl == "offner":
            n_eff = self.compute_n_offner(self.Mdot)
        elif mdl == "hosokawa":
            n_eff = self.compute_n_hosokawa(self.Mdot)
        else:
            raise ValueError(f"Unknown model '{model}'")

        def rhs(lnM, lnR):
            M, R = np.exp(lnM), np.exp(lnR)
            # Hayashi luminosity
            L_hay = 4.0 * np.pi * R**2 * sigma * T_H**4
            # Internal luminosity
            if mdl == "offner":
                L_int = max(L_hay, self.L_ms(M/M_sun))
            else:
                L_int = L_hay
            # Accretion & disk luminosities
            if mdl == "offner":
                f_k    = 0.5
                L_acc  = self.f_acc * f_k * G * M * self.Mdot / R
                L_disk = (1.0 - f_k) * G * M * self.Mdot / R
            else:
                L_acc  = self.f_acc * G * M * self.Mdot / R
                L_disk = 0.0
            # Energy bracket
            bracket = (
                self.f_acc
                + (R/(G*M)) * (psi_I + psi_M - psi_D + L_int/self.Mdot)
            )
            return 2.0 - (2.0 * (5.0 - n_eff) / 3.0) * bracket

        return rhs

    def protostar_track(self, model="old"):
        """
        Compute a protostellar evolution track.

        Returns
        M_arr  : array of masses (g)
        R_arr  : array of radii (cm)
        L_int  : internal luminosity (erg/s)
        L_acc  : accretion-shock luminosity (erg/s)
        L_disk : disk luminosity (erg/s; Offner only)
        """
        mdl = model.lower()
        lnM0 = np.log(0.01 * M_sun)
        # Model-dependent initial radius
        norm = 1e-5 * M_sun / one_year
        if   mdl == "old":
            R0 = 2.5 * R_sun
        elif mdl == "offner":
            R0 = 2.5 * R_sun * (self.Mdot / norm)**0.2
        elif mdl == "hosokawa":
            R0 = 2.5 * R_sun * (self.Mdot / norm)**(1/3)
        else:
            raise ValueError(f"Unknown model '{model}'")
        lnR0 = np.log(R0)

        solver = ODEIntegrator(
            func   = self.dlnR_dlnM_rhs(model),
            dr     = self.step_lnM,
            y      = np.array([lnR0]),
            r      = lnM0,
            rstop  = np.log(self.M_final),
            method = self.method
        )
        if self.method == "rk45":
            lnM_arr, lnR_arr = solver.integrate(tol=self.tol, safety=self.safety)
        else:
            lnM_arr, lnR_arr = solver.integrate()

        M_arr = np.exp(lnM_arr)
        R_arr = np.exp(lnR_arr[:,0])
        L_hay = 4.0 * np.pi * R_arr**2 * sigma * T_H**4

        if mdl == "offner":
            f_k    = 0.5
            L_acc  = self.f_acc * f_k * G * M_arr * self.Mdot / R_arr
            L_disk = (1.0 - f_k) * G * M_arr * self.Mdot / R_arr
            L_int  = np.maximum(L_hay, self.L_ms(M_arr / M_sun))
        else:
            L_acc  = self.f_acc * G * M_arr * self.Mdot / R_arr
            L_disk = 0.0
            L_int  = L_hay

        return M_arr, R_arr, L_int, L_acc, L_disk

    def protostar_df(self, model="old"):
        """
        Run protostar_track(...) and package into a pandas DataFrame.

        Returns
        DataFrame with columns:
          M, R, L_int, L_acc, L_disk (cgs)
          M_sun, R_sun, Lint_sun,
          Lacc_sun, Ldisk_sun, Ltot_sun,
          n, onset, age_s, t_KH_s, t_acc_s
        """
        M_arr, R_arr, Lint, Lacc, Ldisk = self.protostar_track(model)

        Ms = M_arr / M_sun
        Rs = R_arr / R_sun
        Li = Lint   / L_sun
        La = Lacc   / L_sun
        Ld = Ldisk  / L_sun

        m = model.lower()
        if   m == "old":
            n_val = self.compute_n_old(self.Mdot)
        elif m == "offner":
            n_val = self.compute_n_offner(self.Mdot)
        else:
            n_val = self.compute_n_hosokawa(self.Mdot)

        df = pd.DataFrame({
            "M":         M_arr,
            "R":         R_arr,
            "L_int":     Lint,
            "L_acc":     Lacc,
            "L_disk":    Ldisk,
            "M_sun":     Ms,
            "R_sun":     Rs,
            "Lint_sun":  Li,
            "Lacc_sun":  La,
            "Ldisk_sun": Ld,
            "Ltot_sun":  Li + La + Ld,
            "n":         n_val
        })

        # mark deuterium‐burn onset
        on_idx = int(np.argmax(df.Lint_sun > df.Lacc_sun))
        df["onset"] = False
        df.at[on_idx, "onset"] = True

        # compute timescales
        dM = np.diff(M_arr, prepend=M_arr[0])
        df["age_s"]   = np.cumsum(dM) / self.Mdot
        E_tot         = -3.0 / (2.0 * (5.0 - n_val)) * G * M_arr**2 / R_arr
        df["t_KH_s"]  = np.abs(E_tot) / Lint
        df["t_acc_s"] = M_arr / self.Mdot

        # Hosokawa only adjustments
        if m == "hosokawa":
            # core burning polytropic index switch
            df.loc[on_idx:, "n"] = 1.75

            # smooth swelling via a sigmoid centered at t_KH/t_acc = 1.75
            ratios    = df["t_KH_s"] / df["t_acc_s"]
            threshold = 1.75
            width     = 0.05   # controls how gradual the transition is

            # scale 
            scale = 1.0 + 2.0 / (1.0 + np.exp(-(ratios - threshold)/width))

            df["R"]     *= scale
            df["R_sun"] *= scale

        return df

    def generate(self):
        """
        Compute and return DataFrames for all three models.
        """
        return (
            self.protostar_df("old"),
            self.protostar_df("offner"),
            self.protostar_df("hosokawa")
        )
